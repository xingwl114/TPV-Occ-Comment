# 【步骤 1】外部基准加载：继承通用的数据集、优化器和调度策略
_base_ = [
    './_base_/dataset.py',    # 加载数据集相关的 pipeline 配置
    './_base_/optimizer.py',  # 加载优化器配置（如 AdamW 参数）
    './_base_/schedule.py',   # 加载训练周期与学习率衰减策略
]

# 【步骤 2】全局感知定义：设定任务模式与空间范围
occupancy = False             # 是否执行稠密占用预测（此处为 False，主跑 LiDAR 分割）
lovasz_input = 'points'       # Lovasz Loss 的计算对象：基于雷达点云坐标
ce_input = 'voxel'            # 交叉熵 Loss 的计算对象：基于体素格点

# 3D 空间的物理边界：[x_min, y_min, z_min, x_max, y_max, z_max]（单位：米）
point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

# 【步骤 3】几何分辨率配置：定义特征维度与网格大小
_dim_ = 128                   # 隐层特征维度 C
num_heads = 8                 # 多头注意力机制的头数
_pos_dim_ = [48, 48, 32]      # TPV 三个平面（HW, ZH, WZ）各自的位置编码维度
_ffn_dim_ = _dim_*2           # Feedforward 前馈网络的中间层维度
_num_levels_ = 4              # 图像特征提取的层级数（多尺度特征）
_num_cams_ = 6                # 环视摄像头数量（nuScenes 标配）

tpv_h_ = 200                  # TPV 平面在高度（或 Y 轴映射）方向的网格数
tpv_w_ = 200                  # TPV 平面在宽度（或 X 轴映射）方向的网格数
tpv_z_ = 16                   # TPV 平面在深度（或 Z 轴映射）方向的网格数
scale_h = 1                   # 高度缩放因子
scale_w = 1                   # 宽度缩放因子
scale_z = 1                   # 深度缩放因子
tpv_encoder_layers = 5        # TPV 编码器的总层数
num_points_in_pillar = [4, 32, 32] # 图像交叉注意力中，沿柱状区域采样的参考点数
num_points = [8, 64, 64]      # 每个查询点在图像特征图上的采样总点数
hybrid_attn_anchors = 16      # 混合注意力机制中的锚点数量
hybrid_attn_points = 32       # 混合注意力机制中的采样点数
hybrid_attn_init = 0          # 混合注意力的初始化模式

# 最终 3D 网格的逻辑分辨率 [200, 200, 16]
grid_size = [tpv_h_*scale_h, tpv_w_*scale_w, tpv_z_*scale_z]
nbr_class = 17                # 预测类别总数（16 类语义 + 1 类空闲）

# 【步骤 4】Transformer 层级构建：定义特征演化的核心单元
# 类型 A：包含“跨视角交互(CVHA)”和“图像投影(ICA)”的完整层
self_cross_layer = dict(
    type='TPVFormerLayer',
    attn_cfgs=[
        # 组件 1：CVHA 跨视角混合注意力（三平面互相说话）
        dict(
            type='TPVCrossViewHybridAttention',
            tpv_h=tpv_h_,
            tpv_w=tpv_w_,
            tpv_z=tpv_z_,
            num_anchors=hybrid_attn_anchors,
            embed_dims=_dim_,
            num_heads=num_heads,
            num_points=hybrid_attn_points,
            init_mode=hybrid_attn_init,
        ),
        # 组件 2：ICA 图像交叉注意力（从 2D 图像吸取信息）
        dict(
            type='TPVImageCrossAttention',
            pc_range=point_cloud_range,
            num_cams=_num_cams_,
            deformable_attention=dict(
                type='TPVMSDeformableAttention3D', # 3D 多尺度可变形注意力算子
                embed_dims=_dim_,
                num_heads=num_heads,
                num_points=num_points,
                num_z_anchors=num_points_in_pillar,
                num_levels=_num_levels_,
                floor_sampling_offset=False,
                tpv_h=tpv_h_,
                tpv_w=tpv_w_,
                tpv_z=tpv_z_,
            ),
            embed_dims=_dim_,
            tpv_h=tpv_h_,
            tpv_w=tpv_w_,
            tpv_z=tpv_z_,
        )
    ],
    feedforward_channels=_ffn_dim_,   # FFN 通道数
    ffn_dropout=0.1,                  # FFN 的随机失活率
    # 模块执行顺序：视角交互 -> 归一化 -> 图像投影 -> 归一化 -> 前馈网络 -> 归一化
    operation_order=('self_attn', 'norm', 'cross_attn', 'norm', 'ffn', 'norm')
)

# 类型 B：仅包含“跨视角交互(CVHA)”的精简层（用于特征深度细化）
self_layer = dict(
    type='TPVFormerLayer',
    attn_cfgs=[
        dict(
            type='TPVCrossViewHybridAttention',
            tpv_h=tpv_h_,
            tpv_w=tpv_w_,
            tpv_z=tpv_z_,
            num_anchors=hybrid_attn_anchors,
            embed_dims=_dim_,
            num_heads=num_heads,
            num_points=hybrid_attn_points,
            init_mode=hybrid_attn_init,
        )
    ],
    feedforward_channels=_ffn_dim_,
    ffn_dropout=0.1,
    operation_order=('self_attn', 'norm', 'ffn', 'norm')
)

# 【步骤 5】模型全架构装配：整合所有子模块
model = dict(
    type='TPVFormer',
    use_grid_mask=True,               # 启用 GridMask 图像增强
    # TPV 特征聚合器：负责融合三个平面预测结果
    tpv_aggregator = dict(
        type='TPVAggregator',
        tpv_h=tpv_h_,
        tpv_w=tpv_w_,
        tpv_z=tpv_z_,
        nbr_classes=nbr_class,
        in_dims=_dim_,
        hidden_dims=2*_dim_,
        out_dims=_dim_,
        scale_h=scale_h,
        scale_w=scale_w,
        scale_z=scale_z
    ),
    # 骨干网络：ResNet-101，用于基础特征提取
    img_backbone=dict(
        type='ResNet',
        depth=101,                    # 101 层版本
        num_stages=4,                 # 四个特征提取阶段
        out_indices=(1, 2, 3),        # 输出后三个阶段的特征图
        frozen_stages=1,              # 冻结第一阶段参数
        norm_cfg=dict(type='BN2d', requires_grad=False), # 固定批归一化
        norm_eval=True,
        style='caffe',                # 使用 Caffe 风格权重格式
        # 在特定阶段引入可变形卷积 (DCNv2) 提高形状适应性
        dcn=dict(type='DCNv2', deform_groups=1, fallback_on_stride=False), 
        stage_with_dcn=(False, False, True, True)),
    # 颈部网络：特征金字塔 FPN，统一特征尺度
    img_neck=dict(
        type='FPN',
        in_channels=[512, 1024, 2048], # 输入通道来自 ResNet 的不同阶段
        out_channels=_dim_,            # 统一输出特征维度为 128
        start_level=0,
        add_extra_convs='on_output',   # 在输出端添加额外卷积层
        num_outs=4,                    # 输出 4 种尺度的特征图
        relu_before_extra_convs=True),
    # TPV 核心预测头：整合编码器与位置编码
    tpv_head=dict(
        type='TPVFormerHead',
        tpv_h=tpv_h_,
        tpv_w=tpv_w_,
        tpv_z=tpv_z_,
        pc_range=point_cloud_range,
        num_feature_levels=_num_levels_,
        num_cams=_num_cams_,
        embed_dims=_dim_,
        # 编码器实现：5 层混合结构的 Transformer
        encoder=dict(
            type='TPVFormerEncoder',
            tpv_h=tpv_h_,
            tpv_w=tpv_w_,
            tpv_z=tpv_z_,
            num_layers=tpv_encoder_layers,
            pc_range=point_cloud_range,
            num_points_in_pillar=num_points_in_pillar,
            num_points_in_pillar_cross_view=[16, 16, 16],
            return_intermediate=False,
            # 前三层做强投影(ICA+CVHA)，后两层做纯精细化(CVHA)
            transformerlayers=[
                self_cross_layer, # Layer 0
                self_cross_layer, # Layer 1
                self_cross_layer, # Layer 2
                self_layer,       # Layer 3
                self_layer,       # Layer 4
            ]),
        # 位置编码：针对三视角的空间编码逻辑
        positional_encoding=dict(
            type='CustomPositionalEncoding',
            num_feats=_pos_dim_,
            h=tpv_h_,
            w=tpv_w_,
            z=tpv_z_
        )))