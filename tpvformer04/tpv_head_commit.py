import torch
import torch.nn as nn
from torch.nn.init import normal_

from mmcv.runner import BaseModule
from mmseg.models import HEADS
from mmcv.cnn.bricks.transformer import build_positional_encoding, \
    build_transformer_layer_sequence
from mmcv.runner import force_fp32, auto_fp16

from .modules.cross_view_hybrid_attention import TPVCrossViewHybridAttention
from .modules.image_cross_attention import TPVMSDeformableAttention3D


@HEADS.register_module()
class TPVFormerHead(BaseModule):
    """
    TPVFormer 的核心 Head：管理三视角查询向量的初始化与编码过程
    """

    def __init__(self,
                 positional_encoding=None, # 位置编码的配置字典
                 tpv_h=30,                 # TPV 平面在 H 轴（纵向）的分辨率
                 tpv_w=30,                 # TPV 平面在 W 轴（横向）的分辨率
                 tpv_z=30,                 # TPV 平面在 Z 轴（垂直）的分辨率
                 pc_range=[-51.2, -51.2, -5, 51.2, 51.2, 3], # 物理空间感知的 [min, max] 范围
                 num_feature_levels=4,     # 输入的多尺度图像特征层数
                 num_cams=6,               # 输入相机的路数
                 encoder=None,             # Transformer Encoder 的配置字典
                 embed_dims=256,           # 隐藏层特征维度
                 **kwargs):
        super().__init__()

        # 【步骤 1】组件与参数初始化
        self.tpv_h = tpv_h                 # 记录三轴分辨率
        self.tpv_w = tpv_w
        self.tpv_z = tpv_z
        self.pc_range = pc_range           # 记录物理范围
        self.embed_dims = embed_dims       # 记录嵌入维度
        self.num_feature_levels = num_feature_levels # 记录特征层级
        self.num_cams = num_cams           # 记录相机数
        # 计算 3D 空间的实际物理尺寸
        self.real_w = self.pc_range[3] - self.pc_range[0]
        self.real_h = self.pc_range[4] - self.pc_range[1]
        self.real_z = self.pc_range[5] - self.pc_range[2]
        self.fp16_enabled = False          # 默认不开启 FP16

        # 初始化位置编码模块（如正余弦编码或学习型编码）
        self.positional_encoding = build_positional_encoding(positional_encoding)
        # 初始化一个全零的 HW 掩码，用于位置编码器的输入占位
        tpv_mask_hw = torch.zeros(1, tpv_h, tpv_w)
        # 将掩码注册为 buffer，确保其随模型移动且不计入梯度
        self.register_buffer('tpv_mask_hw', tpv_mask_hw)

        # 构建 Transformer 编码器层序列
        self.encoder = build_transformer_layer_sequence(encoder)
        # 【步骤 3】特征增强嵌入：初始化层级嵌入（区分不同尺度的特征）
        self.level_embeds = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        # 初始化相机嵌入（区分不同方位的摄像头）
        self.cams_embeds = nn.Parameter(
            torch.Tensor(self.num_cams, self.embed_dims))
        # 【步骤 2】查询向量 Embedding 化：定义三个平面独立的可学习向量库
        self.tpv_embedding_hw = nn.Embedding(self.tpv_h * self.tpv_w, self.embed_dims)
        self.tpv_embedding_zh = nn.Embedding(self.tpv_z * self.tpv_h, self.embed_dims)
        self.tpv_embedding_wz = nn.Embedding(self.tpv_w * self.tpv_z, self.embed_dims)

    def init_weights(self):
        """初始化 Transformer 的各种权重"""
        # 对线性层等高维参数进行 Xavier 均匀初始化
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # 对特定的注意力模块执行其内部定义的初始化逻辑
        for m in self.modules():
            if isinstance(m, TPVMSDeformableAttention3D) or isinstance(m, TPVCrossViewHybridAttention):
                try:
                    m.init_weight()
                except AttributeError:
                    m.init_weights()
        # 对层级和相机 Embeddings 使用标准正态分布初始化
        normal_(self.level_embeds)
        normal_(self.cams_embeds)

    @auto_fp16(apply_to=('mlvl_feats'))
    def forward(self, mlvl_feats, img_metas):
        """
        前向传播：将 2D 图像特征编码到 TPV Queries 中
        mlvl_feats: 多尺度图像特征列表，每个元素为 (B, N, C, H, W)
        """
        bs = mlvl_feats[0].shape[0]        # 获取批次大小
        dtype = mlvl_feats[0].dtype        # 获取当前数据精度类型
        device = mlvl_feats[0].device      # 获取运行设备

        # TPV 查询向量的提取与精度转换
        tpv_queries_hw = self.tpv_embedding_hw.weight.to(dtype) # 获取顶视图 Embedding 权重
        tpv_queries_zh = self.tpv_embedding_zh.weight.to(dtype) # 获取侧视图 Embedding 权重
        tpv_queries_wz = self.tpv_embedding_wz.weight.to(dtype) # 获取前视图 Embedding 权重
        # 将 Queries 扩展并复制到整个批次维度
        # (10000, 256) -> (1, 10000, 256)->(bs, 10000, 256)
        tpv_queries_hw = tpv_queries_hw.unsqueeze(0).repeat(bs, 1, 1)
        tpv_queries_zh = tpv_queries_zh.unsqueeze(0).repeat(bs, 1, 1)
        tpv_queries_wz = tpv_queries_wz.unsqueeze(0).repeat(bs, 1, 1)
        # 获取位置编码信息
        tpv_mask_hw = self.tpv_mask_hw.expand(bs, -1, -1)       # 扩展掩码
        tpv_pos_hw = self.positional_encoding(tpv_mask_hw).to(dtype) # 生成位置编码
        # 将位置编码展平并调整维度为 (B, H*W, C) 以对齐 Transformer
        tpv_pos_hw = tpv_pos_hw.flatten(2).transpose(1, 2)
        
        # 【步骤 4】图像特征扁平化与增强
        feat_flatten = []                  # 用于存储展平后的多尺度特征
        spatial_shapes = []                # 用于记录各尺度特征图的原始行列形状
        for lvl, feat in enumerate(mlvl_feats):
            bs, num_cam, c, h, w = feat.shape
            spatial_shape = (h, w)
            # 维度转换：(B, N, C, H, W) -> (N, B, H*W, C)
            feat = feat.flatten(3).permute(1, 0, 3, 2) 
            # 注入相机语义：告诉模型这一束光来自哪个摄像头
            feat = feat + self.cams_embeds[:, None, None, :].to(dtype)
            # 注入尺度语义：告诉模型这是清晰的大图还是模糊的小图特征
            feat = feat + self.level_embeds[None, None, lvl:lvl+1, :].to(dtype)
            spatial_shapes.append(spatial_shape) # 记录形状
            feat_flatten.append(feat)            # 加入列表

        # 在空间序列维度上拼接所有尺度的特征
        feat_flatten = torch.cat(feat_flatten, 2) # (num_cam, bs, 总像素点, c)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=device)
        # 计算不同尺度特征在展平序列中的起始索引偏移
        level_start_index = torch.cat((spatial_shapes.new_zeros(
            (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        # 调整形状为 (N, 总像素点, B, C) 以匹配可变形注意力的输入要求
        feat_flatten = feat_flatten.permute(0, 2, 1, 3)  
        
        # 【步骤 5】交互编码执行：调用 Encoder 进行特征聚合
        tpv_embed = self.encoder(
            [tpv_queries_hw, tpv_queries_zh, tpv_queries_wz], # 待更新的三个平面查询
            feat_flatten,                                     # 视觉特征源（作为 Key/Value）
            feat_flatten,
            tpv_h=self.tpv_h,                                 # 传入分辨率参数
            tpv_w=self.tpv_w,
            tpv_z=self.tpv_z,
            tpv_pos=[tpv_pos_hw, None, None],                 # 传入顶视图位置编码
            spatial_shapes=spatial_shapes,                    # 辅助注意力机制定位
            level_start_index=level_start_index,              # 辅助跨尺度索引
            img_metas=img_metas,                              # 包含内外参的元数据
        )
        
        return tpv_embed # 返回处理完成的三视角特征列表