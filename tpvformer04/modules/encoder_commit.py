from mmcv.cnn.bricks.registry import TRANSFORMER_LAYER_SEQUENCE
from mmcv.cnn.bricks.transformer import TransformerLayerSequence
from mmcv.runner import force_fp32, auto_fp16
import numpy as np
import torch
from mmcv.utils import TORCH_VERSION, digit_version
from mmcv.utils import ext_loader
# 加载多尺度可变形注意力的算子扩展（C++ 实现的算子加速）
ext_module = ext_loader.load_ext(
    '_ext', ['ms_deform_attn_backward', 'ms_deform_attn_forward'])

@TRANSFORMER_LAYER_SEQUENCE.register_module()
class TPVFormerEncoder(TransformerLayerSequence):
    """
    TPVFormer 编码器：支持自注意力（平面间交互）与交叉注意力（图像特征提取）
    """

    def __init__(self, *args, tpv_h, tpv_w, tpv_z, pc_range=None, 
                 num_points_in_pillar=[4, 32, 32], return_intermediate=False, 
                 **kwargs):

        super().__init__(*args, **kwargs)
        # 【步骤 1】几何参考点预设：初始化 TPV 空间采样参数
        self.return_intermediate = return_intermediate
        self.tpv_h, self.tpv_w, self.tpv_z = tpv_h, tpv_w, tpv_z
        self.num_points_in_pillar = num_points_in_pillar
        # 验证采样点分布的合理性
        assert num_points_in_pillar[1] == num_points_in_pillar[2] and num_points_in_pillar[1] % num_points_in_pillar[0] == 0
        self.pc_range = pc_range
        self.fp16_enabled = False
        
        # 【背景参数】 bs=1, tpv_h=100, tpv_w=100, tpv_z=8, P=[4, 32, 32]
        # 【步骤 2】三维坐标映射：预生成三个平面的 3D 参考点（用于 SCA 空间交叉注意力）
        # 1. 顶视图 HW：平面 100x100，每根柱子向上采 4 个点
        ref_3d_hw = self.get_reference_points(tpv_h, tpv_w, pc_range[5]-pc_range[2], num_points_in_pillar[0], '3d', device='cpu')
        # 维度：(1, 4, 10000, 3)  <-- [bs, P_hw(4), H*W(10000), (x,y,z)]

        # 2. 侧视图 ZH：平面 8x100，沿 X 轴（宽度）深度方向采 32 个点
        ref_3d_zh = self.get_reference_points(tpv_z, tpv_h, pc_range[3]-pc_range[0], num_points_in_pillar[1], '3d', device='cpu')
        # (a) get_reference_points 原始输出: (1, 32, 800, 3)  <-- [bs, P_zh(32), Z*H(800), (z,y,x)]
        # (b) permute(3, 0, 1, 2) 提到前面: (3, 1, 32, 800)   <-- [(z,y,x), bs, P, Z*H]
        # (c) [[2, 0, 1]] 索引重排: (3, 1, 32, 800)           <-- [(x,z,y), bs, P, Z*H] 对齐标准坐标
        ref_3d_zh = ref_3d_zh.permute(3, 0, 1, 2)[[2, 0, 1]] 
        # (d) permute(1, 2, 3, 0) 还原顺序: (1, 32, 800, 3)  <-- [bs, P_zh(32), Z*H(800), (x,z,y)]
        ref_3d_zh = ref_3d_zh.permute(1, 2, 3, 0)

        # 3. 前视图 WZ：平面 100x8，沿 Y 轴（深度）方向采 32 个点
        ref_3d_wz = self.get_reference_points(tpv_w, tpv_z, pc_range[4]-pc_range[1], num_points_in_pillar[2], '3d', device='cpu')
        # (a) get_reference_points 原始输出: (1, 32, 800, 3)  <-- [bs, P_wz(32), W*Z(800), (x,z,y)]
        # (b) permute(3, 0, 1, 2) 提到前面: (3, 1, 32, 800)   <-- [(x,z,y), bs, P, W*Z]
        # (c) [[1, 2, 0]] 索引重排: (3, 1, 32, 800)           <-- [(z,y,x), bs, P, W*Z]
        ref_3d_wz = ref_3d_wz.permute(3, 0, 1, 2)[[1, 2, 0]] 
        # (d) permute(1, 2, 3, 0) 还原顺序: (1, 32, 800, 3)  <-- [bs, P_wz(32), W*Z(800), (z,y,x)]
        ref_3d_wz = ref_3d_wz.permute(1, 2, 3, 0)
        
        # 4. 注册 Buffer（固化到模型中）
        self.register_buffer('ref_3d_hw', ref_3d_hw) # (1, 4, 10000, 3)
        self.register_buffer('ref_3d_zh', ref_3d_zh) # (1, 32, 800, 3)
        self.register_buffer('ref_3d_wz', ref_3d_wz) # (1, 32, 800, 3)
        
        # 【步骤 3】预生成 2D 参考点（用于 TSA 平面自注意力，只在本平面内采样）
        # 2D 采样点在注意力层会配合 num_levels，所以中间维通常为 1
        ref_2d_hw = self.get_reference_points(tpv_h, tpv_w, dim='2d', bs=1, device='cpu')
        # 维度：(1, 10000, 1, 2)  <-- [bs, H*W, 1_level, (u,v)]
        ref_2d_zh = self.get_reference_points(tpv_z, tpv_h, dim='2d', bs=1, device='cpu')
        # 维度：(1, 800, 1, 2)    <-- [bs, Z*H, 1_level, (u,v)]
        ref_2d_wz = self.get_reference_points(tpv_w, tpv_z, dim='2d', bs=1, device='cpu')
        # 维度：(1, 800, 1, 2)    <-- [bs, W*Z, 1_level, (u,v)]

    @staticmethod
    def get_reference_points(H, W, Z=8, num_points_in_pillar=4, dim='3d', bs=1, device='cuda', dtype=torch.float):
    """
    根据指定维度（2D/3D）生成归一化的网格参考点
    """
    # 生成空间交叉注意力（SCA）所需的 3D 参考点
    if dim == '3d':
        # 1. 在 Z 轴方向生成采样点： (num_points_in_pillar, H, W)
        zs = torch.linspace(0.5, Z - 0.5, num_points_in_pillar, dtype=dtype,
                            device=device).view(-1, 1, 1).expand(num_points_in_pillar, H, W) / Z
        
        # 2. 在 X 轴（宽度）方向生成采样点： (num_points_in_pillar, H, W)
        xs = torch.linspace(0.5, W - 0.5, W, dtype=dtype,
                            device=device).view(1, 1, -1).expand(num_points_in_pillar, H, W) / W
        
        # 3. 在 Y 轴（高度）方向生成采样点： (num_points_in_pillar, H, W)
        ys = torch.linspace(0.5, H - 0.5, H, dtype=dtype,
                            device=device).view(1, -1, 1).expand(num_points_in_pillar, H, W) / H
        
        # 4. 堆叠坐标形成 3D 向量： (num_points_in_pillar, H, W, 3)
        ref_3d = torch.stack((xs, ys, zs), -1) 
        
        # 5. 维度转换第一步：从 (P, H, W, 3) -> (P, 3, H, W)
        ref_3d = ref_3d.permute(0, 3, 1, 2)
        
        # 6. 展平空间维度：从 (P, 3, H, W) -> (P, 3, H*W)
        ref_3d = ref_3d.flatten(2)
        
        # 7. 再次转置对齐 Transformer：从 (P, 3, H*W) -> (P, H*W, 3)
        ref_3d = ref_3d.permute(0, 2, 1)
        
        # 8. 扩展 Batch 维度： (bs, num_points_in_pillar, H*W, 3)
        ref_3d = ref_3d[None].repeat(bs, 1, 1, 1) 
        
        return ref_3d

    # 生成自注意力（TSA）所需的 2D 参考点
    elif dim == '2d':
        # 1. 生成 2D 坐标网格： ref_y, ref_x 均为 (H, W)
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H - 0.5, H, dtype=dtype, device=device),
            torch.linspace(0.5, W - 0.5, W, dtype=dtype, device=device)
        )
        
        # 2. 展平并添加单维度： (1, H*W)
        ref_y = ref_y.reshape(-1)[None] / H
        ref_x = ref_x.reshape(-1)[None] / W
        
        # 3. 堆叠 XY 坐标： (1, H*W, 2)
        ref_2d = torch.stack((ref_x, ref_y), -1)
        
        # 4. 扩展 Batch 并增加层级维度： (bs, H*W, 1, 2)
        ref_2d = ref_2d.repeat(bs, 1, 1).unsqueeze(2)
        
        return ref_2d

    # 【步骤 3】相机投影转换：必须使用 fp32 精度保证投影几何的准确性
    @force_fp32(apply_to=('reference_points', 'img_metas'))
    def point_sampling(self, reference_points, pc_range, img_metas):
        """
        将 3D 参考点映射到各路相机的像素坐标
        输入 reference_points 维度: (B, D, num_query, 3)
        """
        lidar2img = []
        for img_meta in img_metas:
            lidar2img.append(img_meta['lidar2img']) 
        lidar2img = np.asarray(lidar2img)
        # 1. 投影矩阵转换为张量: (B, num_cam, 4, 4)
        lidar2img = reference_points.new_tensor(lidar2img)  
        reference_points = reference_points.clone()

        # 【步骤 1】去归一化：将 [0, 1] 还原为物理世界的 [x, y, z] 米
        # 维度保持不变: (B, D, num_query, 3)
        reference_points[..., 0:1] = reference_points[..., 0:1] * \
            (pc_range[3] - pc_range[0]) + pc_range[0]
        reference_points[..., 1:2] = reference_points[..., 1:2] * \
            (pc_range[4] - pc_range[1]) + pc_range[1]
        reference_points[..., 2:3] = reference_points[..., 2:3] * \
            (pc_range[5] - pc_range[2]) + pc_range[2]

        # 【步骤 2】构建齐次坐标：补充一个 '1' 用于矩阵乘法 [x, y, z] -> [x, y, z, 1]
        # 维度变为: (B, D, num_query, 4)
        reference_points = torch.cat(
            (reference_points, torch.ones_like(reference_points[..., :1])), -1)

        # 【步骤 3】维度大对齐：为了让所有参考点一次性乘上所有相机的矩阵
        # (a) permute: (D, B, num_query, 4)
        reference_points = reference_points.permute(1, 0, 2, 3) 
        D, B, num_query = reference_points.size()[:3]
        num_cam = lidar2img.size(1)

        # (b) view + repeat: 将参考点扩展到每个相机
        # 维度: (D, B, num_cam, num_query, 4, 1) <-- 最后一维 unsqueeze(-1) 变成列向量
        reference_points = reference_points.view(
            D, B, 1, num_query, 4).repeat(1, 1, num_cam, 1, 1).unsqueeze(-1)
        
        # (c) lidar2img 矩阵同步扩展: 
        # 维度: (D, B, num_cam, num_query, 4, 4)
        lidar2img = lidar2img.view(
            1, B, num_cam, 1, 4, 4).repeat(D, 1, 1, num_query, 1, 1)

        # 【核心计算】执行投影：P_pixel = M_lidar2img * P_lidar
        # 矩阵乘法结果 (4x4 * 4x1 = 4x1): (D, B, num_cam, num_query, 4, 1)
        # squeeze(-1) 后维度: (D, B, num_cam, num_query, 4)
        reference_points_cam = torch.matmul(lidar2img.to(torch.float32),
                                            reference_points.to(torch.float32)).squeeze(-1)
        eps = 1e-5

        # 【步骤 4】透视除法：从齐次坐标转为 2D 像素坐标 (u, v)
        # (a) 排除深度小于 0 (相机背面) 的点
        # tpv_mask 维度: (D, B, num_cam, num_query, 1)
        tpv_mask = (reference_points_cam[..., 2:3] > eps)
        
        # (b) u = x/z, v = y/z
        # reference_points_cam 维度变为: (D, B, num_cam, num_query, 2)
        reference_points_cam = reference_points_cam[..., 0:2] / torch.maximum(
            reference_points_cam[..., 2:3], torch.ones_like(reference_points_cam[..., 2:3]) * eps)

        # (c) 归一化到 [0, 1] 方便 Grid Sample 采样
        reference_points_cam[..., 0] /= img_metas[0]['img_shape'][0][1] # 除以宽
        reference_points_cam[..., 1] /= img_metas[0]['img_shape'][0][0] # 除以高

        # 【步骤 5】边界裁剪：只保留落在 [0, 1] 图像范围内的点
        # tpv_mask 维度保持: (D, B, num_cam, num_query, 1)
        tpv_mask = (tpv_mask & (reference_points_cam[..., 1:2] > 0.0)
                    & (reference_points_cam[..., 1:2] < 1.0)
                    & (reference_points_cam[..., 0:1] < 1.0)
                    & (reference_points_cam[..., 0:1] > 0.0))
        
        # 处理异常值
        if digit_version(TORCH_VERSION) >= digit_version('1.8'):
            tpv_mask = torch.nan_to_num(tpv_mask)
        else:
            tpv_mask = tpv_mask.new_tensor(np.nan_to_num(tpv_mask.cpu().numpy()))

        # 【最后：维度大回转】恢复到注意力模块开胃的顺序
        # (a) reference_points_cam 从 (D, B, num_cam, num_query, 2) 
        #     变为: (num_cam, B, num_query, D, 2)
        reference_points_cam = reference_points_cam.permute(2, 1, 3, 0, 4)
        
        # (b) tpv_mask 从 (D, B, num_cam, num_query, 1) 
        #     变为: (num_cam, B, num_query, D)
        tpv_mask = tpv_mask.permute(2, 1, 3, 0, 4).squeeze(-1)

        return reference_points_cam, tpv_mask

    @auto_fp16()
    def forward(self,
                tpv_query,      # 三个平面的特征列表: [HW, ZH, WZ]
                key,            # 图像特征 (Value 来源)
                value,
                *args,
                tpv_h=None,
                tpv_w=None,
                tpv_z=None,
                tpv_pos=None,   # 三视角位置编码列表
                spatial_shapes=None,
                level_start_index=None,
                **kwargs):
        """编码器前向传播主逻辑"""
        output = tpv_query
        intermediate = []
        bs = tpv_query[0].shape[0]

        # 1. 准备投影矩阵和采样掩码
        reference_points_cams, tpv_masks = [], []
        ref_3ds = [self.ref_3d_hw, self.ref_3d_zh, self.ref_3d_wz]
        for ref_3d in ref_3ds:
            # 针对三个 TPV 平面，各自计算其投影到相机的采样位置和有效性掩码
            reference_points_cam, tpv_mask = self.point_sampling(
                ref_3d, self.pc_range, kwargs['img_metas']) 
            reference_points_cams.append(reference_points_cam)
            tpv_masks.append(tpv_mask)
        
        # 准备 2D 自注意力参考点
        ref_2d_hw = self.ref_2d_hw.clone().expand(bs, -1, -1, -1)
        hybird_ref_2d = torch.cat([ref_2d_hw, ref_2d_hw], 0)

        # 【步骤 5】层级迭代编码：循环执行 Transformer 每一层
        for lid, layer in enumerate(self.layers):
            # 将生成的投影几何参数传递给每一层内部的可变形注意力模块
            output = layer(
                tpv_query,
                key,
                value,
                *args,
                tpv_pos=tpv_pos,
                ref_2d=hybird_ref_2d,
                tpv_h=tpv_h,
                tpv_w=tpv_w,
                tpv_z=tpv_z,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                reference_points_cams=reference_points_cams, # 核心几何参数
                tpv_masks=tpv_masks,                         # 核心几何掩码
                **kwargs)
            tpv_query = output # 更新查询向量，用于下一层迭代
            
            # 若配置了返回中间层，则存储中间结果
            if self.return_intermediate:
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        # 返回最终精炼后的 TPV 特征
        return output