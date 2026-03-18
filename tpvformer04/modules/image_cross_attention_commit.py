from mmcv.ops.multi_scale_deform_attn import multi_scale_deformable_attn_pytorch
import warnings
import torch
import torch.nn as nn
from mmcv.cnn import xavier_init, constant_init
from mmcv.cnn.bricks.registry import ATTENTION
from mmcv.cnn.bricks.transformer import build_attention
import math
from mmcv.runner import force_fp32, auto_fp16
from mmcv.runner.base_module import BaseModule
from mmcv.utils import ext_loader
from .multi_scale_deformable_attn_function import MultiScaleDeformableAttnFunction_fp32

# 加载编译好的 C++ 扩展模块，用于加速变形注意力的前向和后向计算
ext_module = ext_loader.load_ext(
    '_ext', ['ms_deform_attn_backward', 'ms_deform_attn_forward'])


@ATTENTION.register_module()
class TPVImageCrossAttention(BaseModule):
    """TPVFormer 中使用的图像跨注意力模块。
    Args:
        embed_dims (int): 注意力层的特征维度，默认 256。
        num_cams (int): 相机数量（如 Waymo 的 5 个或 nuScenes 的 6 个）。
        dropout (float): Dropout 层概率。
        init_cfg (obj): 初始化配置。
        deformable_attention (dict): 内部 MSDeformableAttention3D 的具体配置。
    """

    def __init__(self,
                 embed_dims=256,
                 num_cams=6,
                 pc_range=None,
                 dropout=0.1,
                 init_cfg=None,
                 batch_first=False,
                 deformable_attention=dict(
                     type='MSDeformableAttention3D',
                     embed_dims=256,
                     num_levels=4),
                 tpv_h=None,
                 tpv_w=None,
                 tpv_z=None,
                 **kwargs
                 ):
        super().__init__(init_cfg)

        self.init_cfg = init_cfg
        self.dropout = nn.Dropout(dropout)
        self.pc_range = pc_range
        self.fp16_enabled = False
        # 构建底层的可变形注意力算子（通常是下方的 TPVMSDeformableAttention3D）
        self.deformable_attention = build_attention(deformable_attention)
        self.embed_dims = embed_dims
        self.num_cams = num_cams
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.batch_first = batch_first
        self.tpv_h, self.tpv_w, self.tpv_z = tpv_h, tpv_w, tpv_z
        self.init_weight()

    def init_weight(self):
        """对输出投影层进行初始化。"""
        xavier_init(self.output_proj, distribution='uniform', bias=0.)

    @force_fp32(apply_to=('query', 'key', 'value', 'query_pos', 'reference_points_cam'))
    def forward(self, query, key, value, residual=None, spatial_shapes=None,
                reference_points_cams=None, tpv_masks=None, level_start_index=None, **kwargs):
        """前向传播：完成 3D TPV 到 2D 图像特征的采集"""
        # B: Batch Size (1)
        # L_total: 总查询点数 (10000 + 800 + 800 = 11600)
        # C: 特征维度 (256)
        # N_cam: 相机数 (6)
        # L_feat: 图像特征点总数 (所有尺度加起来，如 13294)
        # D: 每个柱子的采样点数 (如 4 或 32)
        # M: 每个平面在单个相机里的最大有效点数 (由掩码决定，M < L_plane)
        
        # 输入 query 维度: (B, 11600, 256)
        # 输入 key/value 维度: (6, 13294, B, 256)
        
        if key is None: key = query
        if value is None: value = key
        if residual is None: inp_residual = query

        bs, num_query, _ = query.size() # B, 11600

        # 【步骤 1】: 将混合序列拆回三个平面
        # queries[0]: (B, 10000, 256) -> HW
        # queries[1]: (B, 800, 256)   -> ZH
        # queries[2]: (B, 800, 256)   -> WZ
        queries = torch.split(query, [self.tpv_h*self.tpv_w, self.tpv_z*self.tpv_h, self.tpv_w*self.tpv_z], dim=1)
        
        if residual is None:
            slots = [torch.zeros_like(q) for q in queries] # 初始化输出容器，维度同上
            
        indexeses = [] 
        max_lens = []  
        queries_rebatches = [] 
        reference_points_rebatches = [] 

        # 【步骤 2】: 稀疏化处理（只算看得见的点）
        for tpv_idx, tpv_mask in enumerate(tpv_masks):
            # tpv_mask 维度: (6, B, 10000/800, D)
            indexes = []
            for _, mask_per_img in enumerate(tpv_mask):
                # 找出落在图像内的点索引，index_query_per_img 维度: (N_valid,)
                index_query_per_img = mask_per_img[0].sum(-1).nonzero().squeeze(-1)
                indexes.append(index_query_per_img)
            
            # 找到当前 TPV 平面在所有相机中最多的有效点数 M
            max_len = max([len(each) for each in indexes])
            max_lens.append(max_len)
            indexeses.append(indexes)

            reference_points_cam = reference_points_cams[tpv_idx] # (6, B, 10000/800, D, 2)
            D = reference_points_cam.size(3) 

            # 创建 Rebatch 张量（核心优化：减少无效计算）
            # queries_rebatch 维度: (6*B, Max, 256)
            queries_rebatch = queries[tpv_idx].new_zeros([bs * self.num_cams, max_len, self.embed_dims])
            # reference_points_rebatch 维度: (6*B, Max, D, 2)
            reference_points_rebatch = reference_points_cam.new_zeros([bs * self.num_cams, max_len, D, 2])

            # 将有效点填充进连续内存
            for i, reference_points_per_img in enumerate(reference_points_cam):
                for j in range(bs):
                    index_query_per_img = indexes[i]
                    # 将散点填入 rebatch 容器的前 len 位
                    queries_rebatch[j * self.num_cams + i, :len(index_query_per_img)] = queries[tpv_idx][j, index_query_per_img]
                    reference_points_rebatch[j * self.num_cams + i, :len(index_query_per_img)] = reference_points_per_img[j, index_query_per_img]
            
            queries_rebatches.append(queries_rebatch)
            reference_points_rebatches.append(reference_points_rebatch)

        # 整理图像特征维度对齐 Batch
        # key/value 变换后维度: (6*B, 13294, 256)
        num_cams, l, bs, embed_dims = key.shape
        key = key.permute(0, 2, 1, 3).reshape(self.num_cams * bs, l, self.embed_dims)
        value = value.permute(0, 2, 1, 3).reshape(self.num_cams * bs, l, self.embed_dims)

        # 【步骤 3 & 4】: 核心变形注意力采样
        # queries 经过计算后，维度保持: [(6*B, M_hw, 256), (6*B, M_zh, 256), (6*B, M_wz, 256)]
        queries = self.deformable_attention(
            query=queries_rebatches, key=key, value=value,
            reference_points=reference_points_rebatches, 
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index)
        
        # 【步骤 5】: 还原与融合
        for tpv_idx, indexes in enumerate(indexeses):
            for i, index_query_per_img in enumerate(indexes):
                for j in range(bs):
                    # 将采样到的特征累加回原始 TPV 布局: (B, 10000/800, 256)
                    slots[tpv_idx][j, index_query_per_img] += queries[tpv_idx][j * self.num_cams + i, :len(index_query_per_img)]

            # 计算平均掩码，count 维度: (B, 10000/800)
            count = tpv_masks[tpv_idx].sum(-1) > 0
            count = count.permute(1, 2, 0).sum(-1)
            count = torch.clamp(count, min=1.0) 
            # 对被多个相机看到的特征取平均
            slots[tpv_idx] = slots[tpv_idx] / count[..., None]
        
        # 将三个平面重新拼合: (B, 11600, 256)
        slots = torch.cat(slots, dim=1)
        # 输出投影: (B, 11600, 256)
        slots = self.output_proj(slots)

        # 残差连接: (B, 11600, 256)
        return self.dropout(slots) + inp_residual

@ATTENTION.register_module()
class TPVMSDeformableAttention3D(BaseModule):
    """基于可变形 DETR 的多尺度注意力模块，专门为 TPV 结构优化。"""

    def __init__(self,
                 embed_dims=256,
                 num_heads=8,
                 num_levels=4,
                 num_points=[8, 64, 64], # 每个平面的采样点数
                 num_z_anchors=[4, 32, 32], # 每个平面的 3D 锚点数
                 pc_range=None,
                 im2col_step=64,
                 dropout=0.1,
                 batch_first=True,
                 norm_cfg=None,
                 init_cfg=None,
                 floor_sampling_offset=True,
                 tpv_h=None,
                 tpv_w=None,
                 tpv_z=None,
                ):
        super().__init__(init_cfg)
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        self.batch_first = batch_first
        self.output_proj = None
        self.fp16_enabled = False

        # 检查特征维度是否为 2 的幂次，以优化 CUDA 内核效率
        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "You'd better set embed_dims in "
                'MultiScaleDeformAttention to make '
                'the dimension of each attention head a power of 2 '
                'which is more efficient in our CUDA implementation.')

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.num_z_anchors = num_z_anchors
        self.base_num_points = num_points[0]
        self.base_z_anchors = num_z_anchors[0]
        # 计算采样点相对于锚点的倍数关系
        self.points_multiplier = [points // self.base_z_anchors for points in num_z_anchors]
        self.pc_range = pc_range
        self.tpv_h, self.tpv_w, self.tpv_z = tpv_h, tpv_w, tpv_z
        
        # 针对三个平面定义的偏移量预测层
        self.sampling_offsets = nn.ModuleList([
            nn.Linear(embed_dims, num_heads * num_levels * num_points[i] * 2) for i in range(3)
        ])
        self.floor_sampling_offset = floor_sampling_offset
        # 针对三个平面定义的注意力权重预测层
        self.attention_weights = nn.ModuleList([
            nn.Linear(embed_dims, num_heads * num_levels * num_points[i]) for i in range(3)
        ])
        self.value_proj = nn.Linear(embed_dims, embed_dims)

        self.init_weights()

    def init_weights(self):
        """初始化权重，采样偏移初始化在参考点周围以加速收敛。"""
        for i in range(3):
            constant_init(self.sampling_offsets[i], 0.)
            thetas = torch.arange(
                self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
            grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
            grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
                self.num_heads, 1, 1, 2).repeat(1, self.num_levels, self.num_points[i], 1)
            grid_init = grid_init.reshape(self.num_heads, self.num_levels, self.num_z_anchors[i], -1, 2)
            # 让采样点随索引增加向外发散
            for j in range(self.num_points[i] // self.num_z_anchors[i]):
                grid_init[:, :, :, j, :] *= j + 1
        
            self.sampling_offsets[i].bias.data = grid_init.view(-1)
            constant_init(self.attention_weights[i], val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        # 注意：此处原代码 output_proj 初始化前未定义，但在 forward 里由上层调用处理
        if self.output_proj is not None:
            xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    def get_sampling_offsets_and_attention(self, queries):
        """【步骤 3 细节】: 根据输入的 query 预测每个头、每个尺度、每个点的采样偏移和权重。"""
        offsets = []
        attns = []
        for i, (query, fc, attn) in enumerate(zip(queries, self.sampling_offsets, self.attention_weights)):
            bs, l, d = query.shape

            # 预测偏移量并重塑维度，使其包含 (锚点倍数, 2D坐标)
            offset = fc(query).reshape(bs, l, self.num_heads, self.num_levels, self.points_multiplier[i], -1, 2)
            # 展平维度以适配底层 MSDA 算子
            offset = offset.permute(0, 1, 4, 2, 3, 5, 6).flatten(1, 2)
            offsets.append(offset)

            # 预测注意力权重并进行 Softmax 归一化
            attention = attn(query).reshape(bs, l, self.num_heads, -1)
            attention = attention.softmax(-1)
            attention = attention.view(bs, l, self.num_heads, self.num_levels, self.points_multiplier[i], -1)
            attention = attention.permute(0, 1, 4, 2, 3, 5).flatten(1, 2)
            attns.append(attention)
        
        # 合并三个平面的结果
        offsets = torch.cat(offsets, dim=1)
        attns = torch.cat(attns, dim=1)
        return offsets, attns

    def reshape_reference_points(self, reference_points):
        """调整参考点形状以匹配经过 multiplier 扩展后的 query 数量。"""
        reference_point_list = []
        for i, reference_point in enumerate(reference_points):
            bs, l, z_anchors, _  = reference_point.shape
            reference_point = reference_point.reshape(bs, l, self.points_multiplier[i], -1, 2)
            reference_point = reference_point.flatten(1, 2)
            reference_point_list.append(reference_point)
        return torch.cat(reference_point_list, dim=1)
    
    def reshape_output(self, output, lens):
        """将 MSDA 算子输出的展平特征还原并合并（对倍增的采样点输出求和）。"""
        bs, _, d = output.shape
        # 按照各平面的长度和倍数切割
        outputs = torch.split(output, [lens[0]*self.points_multiplier[0], lens[1]*self.points_multiplier[1], lens[2]*self.points_multiplier[2]], dim=1)
        
        # 将 multiplier 维度缩并（求和），恢复原始序列长度
        outputs = [o.reshape(bs, -1, self.points_multiplier[i], d).sum(dim=2) for i, o in enumerate(outputs)]
        return outputs

def forward(self,
                query,                     # 输入列表: [(B, 10000, 256), (B, 800, 256), (B, 800, 256)]
                key=None,
                value=None,                # 图像端特征: (B, 13294, 256)
                identity=None,
                reference_points=None,     # 参考点: (B, 11600, Z, 2)
                spatial_shapes=None,       # 多尺度形状: (N, 2), 如 [[100,100], [50,50]...]
                level_start_index=None,    # 起始索引: (N,), 如 [0, 10000, 12500...]
                **kwargs):
        """核心前向逻辑：完成 Query 到图像特征的精准采样"""

        # B: Batch Size (1)
        # L_{plane}: 当前处理平面的点数（如 HW 的 10000）
        # C: 特征维度 (256)
        # H: 多头注意力的头数 (8)
        # N: 多尺度特征层级 (4)
        # Z: Pillar 上的锚点数量 (如 4 或 32)
        # P: 每个锚点在每个 Level 采样的点数 (如 4)
        # P_{total}: 总采样点数 (Z * P)

        if value is None:
            value = query
        if identity is None:
            identity = query

        # 1. 维度对齐处理
        if not self.batch_first:
            # 转换为 BatchFirst 格式以方便计算维度
            query = [q.permute(1, 0, 2) for q in query]
            value = value.permute(1, 0, 2)

        query_lens = [q.shape[1] for q in query] # [10000, 800, 800]
        bs, num_value, _ = value.shape           # B, 13294, 256
        
        # 校验：确保 Value 总点数等于多尺度图所有像素之和
        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value

        # 2. 对 Value 进行投影并分头处理
        # value 投影后并 reshape: (B, 13294, 8, 32)  <-- [B, num_value, num_heads, embed_dims/num_heads]
        value = self.value_proj(value)
        value = value.view(bs, num_value, self.num_heads, -1)

        # 3. 预测采样偏移和注意力权重
        # sampling_offsets:  (B, 11600, 8, 4, 16, 2)  <-- [B, L_total, H, N, P_total, 2] (假设 P_total=16)
        # attention_weights: (B, 11600, 8, 4, 16)     <-- [B, L_total, H, N, P_total]
        sampling_offsets, attention_weights = self.get_sampling_offsets_and_attention(query)

        # 调整参考点维度使其连续化
        # reference_points: (B, 11600, Z, 2) (Z 对应 num_Z_anchors，如 4 或 32)
        reference_points = self.reshape_reference_points(reference_points)
        
        # 4. 计算 2D 采样位置坐标
        if reference_points.shape[-1] == 2:
            # 归一化因子 (W, H): (N, 2)
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)

            bs, num_query, num_Z_anchors, xy = reference_points.shape # B, 11600, Z, 2
            
            # 【关键一步】扩展参考点，准备与偏移相加
            # reference_points 变为: (B, 11600, 1, 1, Z, 1, 2)
            reference_points = reference_points[:, :, None, None, :, None, :]
            
            # 对偏移量进行归一化
            # sampling_offsets 变换: (B, 11600, 8, 4, P_total, 2) / (1, 1, 1, 4, 1, 2)
            sampling_offsets = sampling_offsets / \
                offset_normalizer[None, None, None, :, None, :]
            
            bs, num_query, num_heads, num_levels, num_all_points, xy = sampling_offsets.shape # P_total 就是 num_all_points
            
            # 将总偏移量按 Z 轴锚点拆解：(B, 11600, 8, 4, Z, P, 2)
            # 这里的 P 是每个高度锚点分配到的采样点数
            sampling_offsets = sampling_offsets.view(
                bs, num_query, num_heads, num_levels, num_Z_anchors, num_all_points // num_Z_anchors, xy)
            
            # 采样点坐标 = 参考锚点 + 预测偏移
            # sampling_locations 维度: (B, 11600, 8, 4, Z, P, 2)
            sampling_locations = reference_points + sampling_offsets
            
            # 验证计算逻辑是否完整覆盖所有采样点
            bs, num_query, num_heads, num_levels, num_points, num_Z_anchors, xy = sampling_locations.shape
            assert num_all_points == num_points * num_Z_anchors

            # 重新压平回 MSDA 算子要求的格式: (B, 11600, 8, 4, P_total, 2)
            sampling_locations = sampling_locations.view(
                bs, num_query, num_heads, num_levels, num_all_points, xy)
            
            # 数值截断逻辑（保持在特征图内）
            if self.floor_sampling_offset:
                sampling_locations = sampling_locations - torch.floor(sampling_locations)

        elif reference_points.shape[-1] == 4:
            # TPV 通常不使用 Bounding Box 形式
            assert False
        else:
            raise ValueError(
                f'Last dim of reference_points must be 2 or 4, but get {reference_points.shape[-1]} instead.')

        # 5. 执行高性能 MSDA 采样
        # 输入形状汇总：
        # value: (B, 13294, 8, 32)
        # sampling_locations: (B, 11600, 8, 4, P_total, 2)
        # attention_weights:  (B, 11600, 8, 4, P_total)
        if torch.cuda.is_available() and value.is_cuda:
            # 强制使用 FP32 算子保证采样精度
            if value.dtype == torch.float16:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            else:
                MultiScaleDeformableAttnFunction = MultiScaleDeformableAttnFunction_fp32
            
            # 调用底层 CUDA 函数
            output = MultiScaleDeformableAttnFunction.apply(
                value, spatial_shapes, level_start_index, sampling_locations,
                attention_weights, self.im2col_step)
        else:
            # CPU 回退路径
            output = multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights)

        # 6. 后处理：将输出特征重塑并聚合回原始 TPV 平面布局
        # output 初始维度: (B, 11600, 256)
        # reshape_output 后变为列表: [(B, 10000, 256), (B, 800, 256), (B, 800, 256)]
        output = self.reshape_output(output, query_lens)
        
        if not self.batch_first:
            # 如果之前调整过维度，这里换回去
            output = [o.permute(1, 0, 2) for o in output]

        return output