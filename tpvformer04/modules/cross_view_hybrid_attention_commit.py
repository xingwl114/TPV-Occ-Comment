from .multi_scale_deformable_attn_function import MultiScaleDeformableAttnFunction_fp32
from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
import warnings
import torch
import torch.nn as nn
from mmcv.cnn import xavier_init, constant_init
from mmcv.cnn.bricks.registry import ATTENTION
import math
from mmcv.runner.base_module import BaseModule

from mmcv.utils import ext_loader
# 加载底层 C++ 算子，处理多尺度可变形注意力的核心逻辑
ext_module = ext_loader.load_ext(
    '_ext', ['ms_deform_attn_backward', 'ms_deform_attn_forward'])


@ATTENTION.register_module()
class TPVCrossViewHybridAttention(BaseModule):
    """
    TPVFormer 的跨视角混合注意力模块：
    利用可变形注意力实现三视角平面（HW, ZH, WZ）之间的特征交互。
    """

    def __init__(self,
                 embed_dims=256,         # 特征嵌入总维度
                 num_heads=8,            # 注意力头数
                 num_levels=4,           # 特征金字塔层级数
                 num_points=4,           # 每个头在每个层级采样的点数
                 im2col_step=64,         # 图像转列的步长
                 dropout=0.1,            # 随机失活率
                 batch_first=True,       # 维度顺序是否为 (Batch, Seq, Dim)
                 norm_cfg=None,          # 归一化配置
                 init_cfg=None,          # 初始化配置
                 num_tpv_queue=2):       # TPV 特征队列长度（用于混合不同视角或时序信息）

        super().__init__(init_cfg)
        # 【步骤 1】结构定义与效率校验
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims 必须能被 num_heads 整除, '
                             f'当前分别为 {embed_dims} 和 {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first
        self.fp16_enabled = False

        # 效率提示：CUDA 实现中，每个头的维度若为 2 的幂（如 32, 64）效率最高
        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "建议将 MultiScaleDeformAttention 的每个头维度设置为 2 的幂，以获得更高 CUDA 效率。")

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.num_tpv_queue = num_tpv_queue
        
        # 定义采样偏移预测层：输出 2D 坐标偏移 (dx, dy)
        self.sampling_offsets = nn.Linear(
            embed_dims * num_tpv_queue, num_tpv_queue * num_heads * num_levels * num_points * 2)
        # 定义注意力权重预测层：输出每个采样点的聚合权重
        self.attention_weights = nn.Linear(embed_dims * num_tpv_queue,
                                           num_tpv_queue * num_heads * num_levels * num_points)
        # 定义 Value 投影层和最终输出投影层
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        # 执行权重初始化
        self.init_weights()

    def init_weights(self):
        """
        【步骤 2】几何先验初始化：设置采样点的初始分布
        """
        constant_init(self.sampling_offsets, 0.)
        # 使用三角函数生成圆环形均匀分布的角度
        thetas = torch.arange(
            self.num_heads,
            dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        # 归一化并重复，为每个头、每个层级、每个队列位置、每个点分配初始方向
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1,
            2).repeat(1, self.num_levels*self.num_tpv_queue, self.num_points, 1)

        # 采样点距离中心逐渐增加（1, 2, 3... 倍半径）
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1

        # 将生成的几何网格写入偏移层的偏置项（Bias）
        self.sampling_offsets.bias.data = grid_init.view(-1)
        # 初始化权重与投影矩阵
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    def forward(self, query, key=None, value=None, identity=None, query_pos=None,
                reference_points=None, spatial_shapes=None, level_start_index=None, **kwargs):
        """前向传播计算逻辑"""
        # B: Batch Size (批次大小)
        # L: num_query (查询点总数，如 HW 平面的 10,000)
        # C: embed_dims (特征维度，如 256)
        # H: num_heads (多头注意力的头数)
        # N: num_levels (多尺度特征层数，如 4 层)
        # P: num_points (每个头在每层采样的点数)
        # Q: num_tpv_queue (特征队列长度，固定为 2)

        # 输入 query 维度: (B, L, C)
        # 输入 reference_points 维度: (B, L, 2)

        # 【步骤 3】特征队列增强：准备待采样的 Value 特征
        if value is None:
            # 构建双路特征队列，将 Query 在 Batch 维拼接
            # value 维度: (2*B, L, C)
            value = torch.cat([query, query], 0)

        if identity is None:
            identity = query
            
        if query_pos is not None:
            # 注入位置编码: (B, L, C)
            query = query + query_pos
            
        if not self.batch_first:
            # 统一调整维度顺序 (如果不是 batch_first 则转换)
            query = query.permute(1, 0, 2) # (B, L, C)
            value = value.permute(1, 0, 2) # (2*B, L, C)
        
        bs, num_query, _ = query.shape # B, L
        _, num_value, _ = value.shape # 2*B, L
        
        # 【核心操作】拼接参考视角特征
        # value[:bs] 取出队列前半部分 (B, L, C)
        # 拼接后 query 维度: (B, L, 2*C)
        query = torch.cat([value[:bs], query], -1)

        # 对 Value 进行线性投影并切分为多头
        # value 维度变换: (2*B, L, C) -> (2*B, L, H, C/H)
        value = self.value_proj(value)
        value = value.reshape(self.num_tpv_queue*bs, num_value, self.num_heads, -1)

        # 【步骤 4】采样参数预测
        # 1. 预测采样点偏移 (sampling_offsets)
        # 经过线性层后 view: (B, L, H, Q, N, P, 2) 即 (B, L, H, 2, N, P, 2)
        sampling_offsets = self.sampling_offsets(query)
        sampling_offsets = sampling_offsets.view(
            bs, num_query, self.num_heads, self.num_tpv_queue, self.num_levels, self.num_points, 2)
        
        # 2. 预测注意力权重 (attention_weights)
        # 初始 view: (B, L, H, Q, N*P)
        attention_weights = self.attention_weights(query).view(
            bs, num_query,  self.num_heads, self.num_tpv_queue, self.num_levels * self.num_points)
        attention_weights = attention_weights.softmax(-1)
        # 再次 view 对齐维度: (B, L, H, 2, N, P)
        attention_weights = attention_weights.view(bs, num_query, self.num_heads,
                                                   self.num_tpv_queue, self.num_levels, self.num_points)

        # 【重要】为了适配 CUDA 算子，将 Queue 维度 (2) 合并到 Batch 维度
        # attention_weights 变为: (2*B, L, H, N, P)
        attention_weights = attention_weights.permute(3, 0, 1, 2, 4, 5)\
            .reshape(bs*self.num_tpv_queue, num_query, self.num_heads, self.num_levels, self.num_points).contiguous()
        # sampling_offsets 变为: (2*B, L, H, N, P, 2)
        sampling_offsets = sampling_offsets.permute(3, 0, 1, 2, 4, 5, 6)\
            .reshape(bs*self.num_tpv_queue, num_query, self.num_heads, self.num_levels, self.num_points, 2)

        # 【步骤 5】空间坐标映射
        if reference_points.shape[-1] == 2:
            # 归一化因子: (N, 2)
            offset_normalizer = torch.stack([spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            # sampling_locations 维度: (2*B, L, H, N, P, 2)
            # 计算公式: 归一化参考点 + (预测偏移 / 对应层级的宽高)
            sampling_locations = reference_points[:, :, None, :, None, :] \
                + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
        
        # 【步骤 6】高性能算子执行
        # 调用 MultiScaleDeformableAttnFunction
        # 输入: value(2B, L, H, C/H), sampling_locations(2B, L, H, N, P, 2), weights(2B, L, H, N, P)
        # output 维度: (2*B, L, C)
        output = MultiScaleDeformableAttnFunction.apply(
            value, spatial_shapes, level_start_index, sampling_locations,
            attention_weights, self.im2col_step)
        
        # 【步骤 7】跨视角特征融合
        # 1. 调整顺序准备切分: (L, C, 2*B)
        output = output.permute(1, 2, 0) 
        
        # 2. 将队列两部分（两个视角）取平均融合
        # 运算: (L, C, B) + (L, C, B) -> (L, C, B)
        output = (output[..., :bs] + output[..., bs:])/self.num_tpv_queue

        # 3. 恢复标准维度: (B, L, C)
        output = output.permute(2, 0, 1)
        # 经过输出投影: (B, L, C)
        output = self.output_proj(output)

        if not self.batch_first:
            output = output.permute(1, 0, 2)

        # 最终输出: (B, L, C)
        return self.dropout(output) + identity