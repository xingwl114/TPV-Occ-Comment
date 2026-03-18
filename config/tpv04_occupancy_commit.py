# 【步骤 1】外部配置继承
_base_ = [
    './_base_/dataset.py',
    './_base_/optimizer.py',
    './_base_/schedule.py',
]

# 【步骤 2】数据集精细化配置：相比上一份文件，这里将数据参数显式封装
dataset_params = dict(
    version = "v1.0-trainval",                      # nuScenes 数据集版本
    ignore_label = 0,                               # 训练中忽略的标签 ID
    fill_label = 17,                                # 无效区域填充标签（通常代表 empty）
    fixed_volume_space = True,                      # 使用固定体积的 3D 空间
    label_mapping = "./config/label_mapping/nuscenes-noIgnore.yaml", # 标签映射表路径
    max_volume_space = [51.2, 51.2, 3],             # 感知范围最大边界 [x, y, z]
    min_volume_space = [-51.2, -51.2, -5],          # 感知范围最小边界 [x, y, z]
)

# 【步骤 3】占用任务开关：核心任务变更
occupancy = True                                    # 开启语义占用预测模式
lovasz_input = 'voxel'                              # Lovasz Loss 监督对象改为稠密体素
ce_input = 'voxel'                                  # 交叉熵 Loss 监督对象改为稠密体素

# 3D 空间物理范围（保持不变）
point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

# 【步骤 4】特征空间配置：增加深度，压缩分辨率
_dim_ = 256                                         # 特征维度翻倍（128 -> 256），增强单点表达能力
_pos_dim_ = _dim_//2                                # 位置编码维度设为特征维度的一半
_ffn_dim_ = _dim_*2                                 # FFN 中间层维度
_num_levels_ = 4                                    # 图像特征层级数
_num_cams_ = 6                                      # 摄像头数量
tpv_h_ = 100                                        # TPV 平面高度分辨率减半 (200 -> 100)
tpv_w_ = 100                                        # TPV 平面宽度分辨率减半 (200 -> 100)
tpv_z_ = 8                                          # TPV 平面深度分辨率减半 (16 -> 8)
scale_h = 1                                         
scale_w = 1
scale_z = 1
grid_size = [tpv_h_*scale_h, tpv_w_*scale_w, tpv_z_*scale_z] # 最终网格尺寸 [100, 100, 8]
num_points_in_pillar = [4, 32, 32]                  # 沿 Pillar 方向的采样点数
num_points = [8, 64, 64]                            # 图像采样总点数
nbr_class = 18                                      # 类别总数（增加了一类 empty/fill）

# 【步骤 5】模型组件配置
model = dict(
    type='TPVFormer',
    use_grid_mask=True,                             # 启用 GridMask 增强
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
    img_backbone=dict(
        type='ResNet',
        depth=101,
        num_stages=4,
        out_indices=(1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=False),
        norm_eval=True,
        style='caffe',
        dcn=dict(type='DCNv2', deform_groups=1, fallback_on_stride=False), 
        stage_with_dcn=(False, False, True, True)),
    img_neck=dict(
        type='FPN',
        in_channels=[512, 1024, 2048],
        out_channels=_dim_,
        start_level=0,
        add_extra_convs='on_output',
        num_outs=4,
        relu_before_extra_convs=True),
    tpv_head=dict(
        type='TPVFormerHead',
        tpv_h=tpv_h_,
        tpv_w=tpv_w_,
        tpv_z=tpv_z_,
        pc_range=point_cloud_range,
        num_feature_levels=_num_levels_,
        num_cams=_num_cams_,
        embed_dims=_dim_,
        # 位置编码逻辑变更
        positional_encoding=dict(
            type='LearnedPositionalEncoding',       # 使用学习型位置编码，而非自定义映射
            num_feats=_pos_dim_,
            row_num_embed=tpv_h_,
            col_num_embed=tpv_w_),
        encoder=dict(
            type='TPVFormerEncoder',
            tpv_h=tpv_h_,
            tpv_w=tpv_w_,
            tpv_z=tpv_z_,
            num_layers=3,                           # 层数变少（5层 -> 3层）
            pc_range=point_cloud_range,
            num_points_in_pillar=num_points_in_pillar,
            return_intermediate=False,
            transformerlayers=dict(
                type='TPVFormerLayer',
                attn_cfgs=[
                    dict(
                        type='TPVCrossViewHybridAttention', # CVHA 模块
                        embed_dims=_dim_,
                        num_levels=1),
                    dict(
                        type='TPVImageCrossAttention',      # ICA 模块
                        pc_range=point_cloud_range,
                        deformable_attention=dict(
                            type='TPVMSDeformableAttention3D',
                            embed_dims=_dim_,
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
                feedforward_channels=_ffn_dim_,
                ffn_dropout=0.1,
                # 模块操作顺序：视角交互 -> 归一化 -> 图像交互 -> 归一化 -> FFN -> 归一化
                operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                 'ffn', 'norm')))),)