import torch, torch.nn as nn, torch.nn.functional as F
from mmcv.runner import BaseModule
from mmseg.models import HEADS

@HEADS.register_module()
class TPVAggregator(BaseModule):
    """
    TPV 聚合器：将三视角平面特征转化为 3D 体素或点云的语义预测
    """
    def __init__(
        self, tpv_h, tpv_w, tpv_z, nbr_classes=20, 
        in_dims=64, hidden_dims=128, out_dims=None,
        scale_h=2, scale_w=2, scale_z=2, use_checkpoint=True
    ):
        super().__init__()
        # 初始化 TPV 平面的基本分辨率
        self.tpv_h = tpv_h # Y 轴方向
        self.tpv_w = tpv_w # X 轴方向
        self.tpv_z = tpv_z # Z 轴方向
        # 初始化各个轴的缩放比例（用于提高预测精度）
        self.scale_h = scale_h
        self.scale_w = scale_w
        self.scale_z = scale_z

        out_dims = in_dims if out_dims is None else out_dims

        # 定义轻量化 MLP 解码器：Linear -> Softplus激活 -> Linear
        self.decoder = nn.Sequential(
            nn.Linear(in_dims, hidden_dims),
            nn.Softplus(),
            nn.Linear(hidden_dims, out_dims)
        )

        # 最终分类层：将特征映射到类别数
        self.classifier = nn.Linear(out_dims, nbr_classes)
        self.classes = nbr_classes
        self.use_checkpoint = use_checkpoint # 是否使用梯度检查点（节省显存）
    
    def forward(self, tpv_list, points=None):
        """
        前向传播：聚合三视角特征
        tpv_list 包含三个平面的特征序列
        """
        # 【步骤 1】维度重塑与对齐：将序列化特征还原为 2D 图像张量格式
        tpv_hw, tpv_zh, tpv_wz = tpv_list[0], tpv_list[1], tpv_list[2]
        bs, _, c = tpv_hw.shape
        # HW 平面：(B, C, H, W)
        tpv_hw = tpv_hw.permute(0, 2, 1).reshape(bs, c, self.tpv_h, self.tpv_w)
        # ZH 平面：(B, C, Z, H)
        tpv_zh = tpv_zh.permute(0, 2, 1).reshape(bs, c, self.tpv_z, self.tpv_h)
        # WZ 平面：(B, C, W, Z)
        tpv_wz = tpv_wz.permute(0, 2, 1).reshape(bs, c, self.tpv_w, self.tpv_z)

        # 【步骤 2】空间分辨率缩放：通过双线性插值调整平面大小
        if self.scale_h != 1 or self.scale_w != 1:
            tpv_hw = F.interpolate(
                tpv_hw, 
                size=(self.tpv_h*self.scale_h, self.tpv_w*self.scale_w),
                mode='bilinear'
            )
        if self.scale_z != 1 or self.scale_h != 1:
            tpv_zh = F.interpolate(
                tpv_zh, 
                size=(self.tpv_z*self.scale_z, self.tpv_h*self.scale_h),
                mode='bilinear'
            )
        if self.scale_w != 1 or self.scale_z != 1:
            tpv_wz = F.interpolate(
                tpv_wz, 
                size=(self.tpv_w*self.scale_w, self.tpv_z*self.scale_z),
                mode='bilinear'
            )
        
        # 路径分支：如果提供了具体的点坐标（通常用于评估或 LiDAR 分割）
        if points is not None:
            # 【步骤 3】点查询采样：针对 3D 坐标获取其在 TPV 平面上的投影特征
            _, n, _ = points.shape
            points = points.reshape(bs, 1, n, 3) # 调整形状以适配 grid_sample
            # 坐标归一化：将物理坐标或索引映射到 [-1, 1] 区间
            points[..., 0] = points[..., 0] / (self.tpv_w*self.scale_w) * 2 - 1
            points[..., 1] = points[..., 1] / (self.tpv_h*self.scale_h) * 2 - 1
            points[..., 2] = points[..., 2] / (self.tpv_z*self.scale_z) * 2 - 1
            
            # 在 HW 平面采样（使用 X, Y 坐标）
            sample_loc = points[:, :, :, [0, 1]]
            tpv_hw_pts = F.grid_sample(tpv_hw, sample_loc).squeeze(2) # (bs, c, n)
            # 在 ZH 平面采样（使用 Y, Z 坐标）
            sample_loc = points[:, :, :, [1, 2]]
            tpv_zh_pts = F.grid_sample(tpv_zh, sample_loc).squeeze(2)
            # 在 WZ 平面采样（使用 Z, X 坐标）
            sample_loc = points[:, :, :, [2, 0]]
            tpv_wz_pts = F.grid_sample(tpv_wz, sample_loc).squeeze(2)

            # 【步骤 4】空间特征广播：将 2D 平面拉伸为全比例 3D 体素块
            # HW 平面沿 Z 轴广播
            tpv_hw_vox = tpv_hw.unsqueeze(-1).permute(0, 1, 3, 2, 4).expand(-1, -1, -1, -1, self.scale_z*self.tpv_z)
            # ZH 平面沿 X 轴广播
            tpv_zh_vox = tpv_zh.unsqueeze(-1).permute(0, 1, 4, 3, 2).expand(-1, -1, self.scale_w*self.tpv_w, -1, -1)
            # WZ 平面沿 Y 轴广播
            tpv_wz_vox = tpv_wz.unsqueeze(-1).permute(0, 1, 2, 4, 3).expand(-1, -1, -1, self.scale_h*self.tpv_h, -1)
        
            # 三视图特征相加融合：融合体素和点查询特征
            fused_vox = (tpv_hw_vox + tpv_zh_vox + tpv_wz_vox).flatten(2) # 展平体素维度
            fused_pts = tpv_hw_pts + tpv_zh_pts + tpv_wz_pts
            fused = torch.cat([fused_vox, fused_pts], dim=-1) # (bs, c, 体素总数 + 点数)
            
            # 【步骤 5】语义解码与分类：计算预测结果
            fused = fused.permute(0, 2, 1) # 准备进入 MLP
            if self.use_checkpoint:
                # 使用梯度检查点显著降低显存占用
                fused = torch.utils.checkpoint.checkpoint(self.decoder, fused)
                logits = torch.utils.checkpoint.checkpoint(self.classifier, fused)
            else:
                # 3. 正常解码：通过 MLP（decoder）增强特征，再通过线性层（classifier）映射到类别数
                # logits 维度: (bs, total_len, classes)
                fused = self.decoder(fused)
                logits = self.classifier(fused)
            
            logits = logits.permute(0, 2, 1)
            # 将混合结果重新拆分为体素 Logits 和点 Logits
            logits_vox = logits[:, :, :(-n)].reshape(bs, self.classes, self.scale_w*self.tpv_w, self.scale_h*self.tpv_h, self.scale_z*self.tpv_z)
            logits_pts = logits[:, :, (-n):].reshape(bs, self.classes, n, 1, 1)
            return logits_vox, logits_pts
            
        else:
            # 路径分支：仅生成纯 3D 体素预测结果（不考虑特定查询点）
            # 执行与上述步骤 4 相同的广播逻辑
            tpv_hw = tpv_hw.unsqueeze(-1).permute(0, 1, 3, 2, 4).expand(-1, -1, -1, -1, self.scale_z*self.tpv_z)
            tpv_zh = tpv_zh.unsqueeze(-1).permute(0, 1, 4, 3, 2).expand(-1, -1, self.scale_w*self.tpv_w, -1, -1)
            tpv_wz = tpv_wz.unsqueeze(-1).permute(0, 1, 2, 4, 3).expand(-1, -1, -1, self.scale_h*self.tpv_h, -1)
        
            # 三向求和融合
            fused = tpv_hw + tpv_zh + tpv_wz
            fused = fused.permute(0, 2, 3, 4, 1) # (bs, w, h, z, c)
            
            # 【步骤 5.1】语义分类处理
            if self.use_checkpoint:
                fused = torch.utils.checkpoint.checkpoint(self.decoder, fused)
                logits = torch.utils.checkpoint.checkpoint(self.classifier, fused)
            else:
                fused = self.decoder(fused)
                logits = self.classifier(fused)
            
            # 返回 3D 语义 Logits 张量
            logits = logits.permute(0, 4, 1, 2, 3)
            return logits