import copy
import warnings

import torch
from mmcv import ConfigDict
from mmcv.cnn import build_norm_layer
from mmcv.runner.base_module import BaseModule, ModuleList
from mmcv.cnn.bricks.registry import TRANSFORMER_LAYER
from mmcv.cnn.bricks.transformer import build_feedforward_network, build_attention


@TRANSFORMER_LAYER.register_module()
class TPVFormerLayer(BaseModule):
    """
    视觉 Transformer 的基础层，针对 TPVFormer 进行了定制。
    支持灵活的操作顺序配置（operation_order）和多种注意力模块的组合。
    """

    def __init__(self,
                 attn_cfgs=None,
                 ffn_cfgs=dict(
                     type='FFN',
                     feedforward_channels=1024,
                     num_fcs=2,
                     ffn_drop=0.,
                     act_cfg=dict(type='ReLU', inplace=True),
                 ),
                 operation_order=None,
                 norm_cfg=dict(type='LN'),
                 init_cfg=None,
                 batch_first=True,
                 **kwargs):
        # 处理已弃用的参数名称，确保向后兼容性
        deprecated_args = dict(
            feedforward_channels='feedforward_channels',
            ffn_dropout='ffn_drop',
            ffn_num_fcs='num_fcs')
        for ori_name, new_name in deprecated_args.items():
            if ori_name in kwargs:
                warnings.warn(
                    f'The arguments `{ori_name}` in BaseTransformerLayer '
                    f'has been deprecated, now you should set `{new_name}` '
                    f'and other FFN related arguments '
                    f'to a dict named `ffn_cfgs`. ')
                ffn_cfgs[new_name] = kwargs[ori_name]

        super().__init__(init_cfg)

        self.batch_first = batch_first # 是否 Batch 维度优先

        # 【步骤 1】组件动态构建：计算注意力模块数量并构建
        num_attn = operation_order.count('self_attn') + operation_order.count(
            'cross_attn')
        if isinstance(attn_cfgs, dict):
            # 如果配置是字典，则为所有注意力层复制相同的配置
            attn_cfgs = [copy.deepcopy(attn_cfgs) for _ in range(num_attn)]
        else:
            # 否则确保配置列表长度与操作顺序中的注意力数量一致
            assert num_attn == len(attn_cfgs), f'The length ' \
                f'of attn_cfg {num_attn} is ' \
                f'not consistent with the number of attention' \
                f'in operation_order {operation_order}.'

        self.num_attn = num_attn
        self.operation_order = operation_order
        self.norm_cfg = norm_cfg
        # 判定是否为 Pre-Norm 结构：如果第一个操作是 norm 则为 True
        self.pre_norm = operation_order[0] == 'norm'
        self.attentions = ModuleList()

        index = 0
        for operation_name in operation_order:
            if operation_name in ['self_attn', 'cross_attn']:
                # 检查并设置 batch_first 属性对齐
                if 'batch_first' in attn_cfgs[index]:
                    assert self.batch_first == attn_cfgs[index]['batch_first']
                else:
                    attn_cfgs[index]['batch_first'] = self.batch_first
                # 构建注意力实例
                attention = build_attention(attn_cfgs[index])
                # 标记该算子在层内的具体职责（自注意力或交叉注意力）
                attention.operation_name = operation_name
                self.attentions.append(attention)
                index += 1

        # 获取第一个注意力模块的嵌入维度作为本层的基准维度
        self.embed_dims = self.attentions[0].embed_dims

        # 构建前馈网络 (FFN) 组件
        self.ffns = ModuleList()
        num_ffns = operation_order.count('ffn')
        if isinstance(ffn_cfgs, dict):
            ffn_cfgs = ConfigDict(ffn_cfgs)
        if isinstance(ffn_cfgs, dict):
            ffn_cfgs = [copy.deepcopy(ffn_cfgs) for _ in range(num_ffns)]
        assert len(ffn_cfgs) == num_ffns
        for ffn_index in range(num_ffns):
            # 确保 FFN 的维度与本层一致
            if 'embed_dims' not in ffn_cfgs[ffn_index]:
                ffn_cfgs[ffn_index]['embed_dims'] = self.embed_dims
            else:
                assert ffn_cfgs[ffn_index]['embed_dims'] == self.embed_dims

            self.ffns.append(build_feedforward_network(ffn_cfgs[ffn_index]))

        # 构建归一化 (Norm) 层组件
        self.norms = ModuleList()
        num_norms = operation_order.count('norm')
        for _ in range(num_norms):
            # build_norm_layer 返回 (name, layer)，这里只取 layer
            self.norms.append(build_norm_layer(norm_cfg, self.embed_dims)[1])

    def forward(self,
                query,                     # 输入的查询张量（三个平面的列表）
                key=None,                  # 图像特征键值对（Key）
                value=None,                # 图像特征键值对（Value）
                tpv_pos=None,              # 三视角的各自位置编码
                ref_2d=None,               # 自注意力用的 2D 参考点
                tpv_h=None,                # TPV 分辨率 H
                tpv_w=None,                # TPV 分辨率 W
                tpv_z=None,                # TPV 分辨率 Z
                reference_points_cams=None, # ICA 用的投影相机坐标
                tpv_masks=None,            # 投影掩码
                spatial_shapes=None,       # 特征图形状
                level_start_index=None,    # 特征层级索引
                **kwargs):
        """前向传播逻辑"""

        # 【步骤 2】层级顺序解析：维护各组件的调用索引
        norm_index = 0
        attn_index = 0
        ffn_index = 0
        identity = query # 初始化残差连接起点

        for layer in self.operation_order:
            # 【步骤 3】跨视角混合交互 (CVHA)
            if layer == 'self_attn':
                # 这里的自注意力执行三视图间的特征聚合
                query_0 = self.attentions[attn_index](
                    query[0],              # 取出 HW 平面特征
                    None,
                    None,
                    identity if self.pre_norm else None, # 如果是 prenorm，则输入残差前的特征
                    query_pos=tpv_pos[0],  # 注入位置编码
                    reference_points=ref_2d,
                    # 将平面形状包装为 Tensor 传给注意力算子
                    spatial_shapes=torch.tensor([[tpv_h, tpv_w]], device=query[0].device),
                    level_start_index=torch.tensor([0], device=query[0].device),
                    **kwargs)
                attn_index += 1
                # 将处理后的 HW 特征与未变的 ZH, WZ 平面拼接，形成统一处理序列
                query = torch.cat([query_0, query[1], query[2]], dim=1)
                identity = query           # 更新残差起点

            elif layer == 'norm':
                # 执行层归一化
                query = self.norms[norm_index](query)
                norm_index += 1

            # 【步骤 4】多相机特征吸纳 (ICA)
            elif layer == 'cross_attn':
                # 这里执行从多视角图像提取特征的操作
                query = self.attentions[attn_index](
                    query,                 # 输入已合并的三视角特征
                    key,                   # 图像特征池
                    value,
                    identity if self.pre_norm else None,
                    # 传入关键的几何几何参数：投影坐标和有效性掩码
                    reference_points_cams=reference_points_cams,
                    tpv_masks=tpv_masks,
                    spatial_shapes=spatial_shapes,
                    level_start_index=level_start_index,
                    **kwargs)
                attn_index += 1
                identity = query           # 更新残差起点

            # 【步骤 5】非线性特征映射 (FFN)
            elif layer == 'ffn':
                query = self.ffns[ffn_index](
                    query, identity if self.pre_norm else None)
                ffn_index += 1
        
        # 【步骤 6】视角特征拆分：将计算后的长序列重新按分辨率拆回三个平面列表
        query = torch.split(query, [tpv_h*tpv_w, tpv_z*tpv_h, tpv_w*tpv_z], dim=1)
        return query # 返回更新后的 [TPV_HW, TPV_ZH, TPV_WZ]