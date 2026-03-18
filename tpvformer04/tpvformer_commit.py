from mmcv.runner import force_fp32, auto_fp16, BaseModule
from mmseg.models import SEGMENTORS, builder
import warnings
from dataloader.grid_mask import GridMask

@SEGMENTORS.register_module()
class TPVFormer(BaseModule):
    """
    TPVFormer 主模型类：实现从多视角图像到三视角（TPV）特征的端到端转换
    """
    def __init__(self,
                 use_grid_mask=False,    # 是否在训练中使用 GridMask 数据增强
                 img_backbone=None,      # 图像骨干网络配置（如 ResNet）
                 img_neck=None,          # 图像颈部网络配置（如 FPN）
                 tpv_head=None,          # TPV 编码器头部配置（含 ICA 和 CVHA）
                 pretrained=None,        # 预训练权重路径字典
                 tpv_aggregator=None,    # TPV 特征聚合模块配置
                 **kwargs,
                 ):

        super().__init__()

        # 【步骤 1】组件构建：根据配置字典实例化各个子模块
        if tpv_head:
            # 构建 TPV 编码器头部，负责生成三视图特征
            self.tpv_head = builder.build_head(tpv_head)
        if img_backbone:
            # 构建图像特征提取器（Backbone）
            self.img_backbone = builder.build_backbone(img_backbone)
        if img_neck:
            # 构建特征融合网络（Neck）
            self.img_neck = builder.build_neck(img_neck)
        if tpv_aggregator:
            # 构建聚合器，负责将 TPV 平面特征映射回 3D 空间
            self.tpv_aggregator = builder.build_head(tpv_aggregator)

        # 处理预训练权重加载逻辑
        if pretrained is None:
            img_pretrained = None
        elif isinstance(pretrained, dict):
            img_pretrained = pretrained.get('img', None)
        else:
            raise ValueError(
                f'pretrained should be a dict, got {type(pretrained)}')

        if img_backbone:
            if img_pretrained is not None:
                # 兼容性警告：提示使用新的 init_cfg 方式加载权重
                warnings.warn('DeprecationWarning: pretrained is a deprecated \
                    key, please consider using init_cfg')
                # 为骨干网络设置预训练路径
                self.img_backbone.init_cfg = dict(
                    type='Pretrained', checkpoint=img_pretrained)

        # 初始化 GridMask 增强算子，设定旋转、比例及触发概率
        self.grid_mask = GridMask(
            True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.use_grid_mask = use_grid_mask
        self.fp16_enabled = False # 默认不开启半精度，后续由装饰器控制

    @auto_fp16(apply_to=('img'))
    def extract_img_feat(self, img, use_grid_mask=None):
        """
        核心步骤：提取多视角图像的特征图
        """
        # 【步骤 2】图像特征提取流水线
        B = img.size(0) # 获取批次大小
        if img is not None:
            # 获取 5 维输入：Batch, Num_Cams, Channel, Height, Width
            B, N, C, H, W = img.size()
            # 变形为 (B*N, C, H, W) 以便批量送入 2D 卷积网络
            img = img.reshape(B * N, C, H, W)
            
            # 判定是否使用 GridMask 增强
            if use_grid_mask is None:
                use_grid_mask = self.use_grid_mask
            if use_grid_mask:
                # 对图像应用网格遮挡增强
                img = self.grid_mask(img)

            # 通过 Backbone 提取多尺度特征
            img_feats = self.img_backbone(img)
            # 确保输出格式为列表
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        
        # 若定义了 Neck (如 FPN)，则进一步融合多尺度特征
        if hasattr(self, 'img_neck'):
            img_feats = self.img_neck(img_feats)

        # 【步骤 3】特征空间维度还原
        img_feats_reshaped = []
        for img_feat in img_feats:
            # 将 (B*N, C, h, w) 还原回 (B, N, C, h, w)
            BN, C, H, W = img_feat.size()
            img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))
        return img_feats_reshaped # 返回还原后的多尺度特征列表

    @auto_fp16(apply_to=('img', 'points'))
    def forward(self,
                points=None,      # 用于查询的 3D 点坐标（LiDAR 点或 Voxel 质心）
                img_metas=None,   # 包含相机参数、投影矩阵等的元数据
                img=None,         # 输入的 6 路环视图像张量
                use_grid_mask=None,
        ):
        """
        前向传播主函数
        """
        # 1. 提取 2D 图像特征
        img_feats = self.extract_img_feat(img=img, use_grid_mask=use_grid_mask)
        
        # 【步骤 4】TPV 特征转换
        # 调用 tpv_head 将 2D 特征通过注意力机制投影到 HW, ZH, WZ 三个平面
        outs = self.tpv_head(img_feats, img_metas)
        
        # 【步骤 5】全比例特征聚合
        # 调用 aggregator 将 TPV 三视图特征进行融合，并对 points 所在位置进行预测
        outs = self.tpv_aggregator(outs, points)
        
        return outs # 返回预测结果（通常为语义分类概率）