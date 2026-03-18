import numpy as np
import torch
import numba as nb
from torch.utils import data
from dataloader.transform_3d import PadMultiViewImage, NormalizeMultiviewImage, \
    PhotoMetricDistortionMultiViewImage, RandomScaleImageMultiViewImage

# 设置图像归一化参数：nuScenes 常用均值，std 为 1 保持像素比例
img_norm_cfg = dict(
    mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)

class DatasetWrapper_NuScenes(data.Dataset):
    """
    数据加载器的封装类：负责将 Point 级的 nuScenes 标签转换为 Voxel 级的监督信号
    """
    def __init__(self, in_dataset, grid_size, fill_label=0,
                 fixed_volume_space=False, max_volume_space=[51.2, 51.2, 3], 
                 min_volume_space=[-51.2, -51.2, -5], phase='train', scale_rate=1):
        # 【步骤 1】组件初始化：定义物理空间范围与图像增强流水线
        self.imagepoint_dataset = in_dataset        # 内部的基础数据集实例
        self.grid_size = np.asarray(grid_size)       # 目标体素网格尺寸 (如 200, 200, 16)
        self.fill_label = fill_label                 # 无点体素的默认填充类别 (通常为 empty)
        self.fixed_volume_space = fixed_volume_space # 是否使用固定的物理空间尺寸
        self.max_volume_space = max_volume_space     # 3D 空间的最大坐标边界 (x, y, z)
        self.min_volume_space = min_volume_space     # 3D 空间的最小坐标边界 (x, y, z)

        # 根据缩放率和训练阶段配置变换算子
        if scale_rate != 1:
            if phase == 'train':
                transforms = [
                    PhotoMetricDistortionMultiViewImage(),    # 训练集：光度畸变增强
                    NormalizeMultiviewImage(**img_norm_cfg),   # 图像归一化
                    RandomScaleImageMultiViewImage([scale_rate]), # 随机缩放图像
                    PadMultiViewImage(size_divisor=32)        # 补齐至 32 像素倍数，适配网络输入
                ]
            else:
                transforms = [
                    NormalizeMultiviewImage(**img_norm_cfg),   # 验证集：仅执行必要变换
                    RandomScaleImageMultiViewImage([scale_rate]),
                    PadMultiViewImage(size_divisor=32)
                ]
        else:
            if phase == 'train':
                transforms = [
                    PhotoMetricDistortionMultiViewImage(),
                    NormalizeMultiviewImage(**img_norm_cfg),
                    PadMultiViewImage(size_divisor=32)
                ]
            else:
                transforms = [
                    NormalizeMultiviewImage(**img_norm_cfg),
                    PadMultiViewImage(size_divisor=32)
                ]
        self.transforms = transforms # 存储组合好的变换算子列表

    def __len__(self):
        '返回底层数据集的总样本数'
        return len(self.imagepoint_dataset)

    def __getitem__(self, index):
        # 从底层数据集获取原始数据 (图像、元数据、点云XYZ、点标签)
        data = self.imagepoint_dataset[index]
        imgs, img_metas, xyz, labels = data

        # 【步骤 2】多维数据增强：同步处理多视角图像及其对应的投影矩阵
        imgs_dict = {'img': imgs, 'lidar2img': img_metas['lidar2img']}
        for t in self.transforms:
            imgs_dict = t(imgs_dict) # 依次执行图像增强变换
        imgs = imgs_dict['img']
        # 转换维度顺序为 PyTorch 规范：(Height, Width, Channel) -> (Channel, Height, Width)
        imgs = [img.transpose(2, 0, 1) for img in imgs]

        # 更新变换后产生的元数据信息
        img_metas['img_shape'] = imgs_dict['img_shape']
        img_metas['lidar2img'] = imgs_dict['lidar2img']

        # 【步骤 3】坐标空间离散化：将点云坐标系映射到 Voxel 网格索引
        assert self.fixed_volume_space
        max_bound = np.asarray(self.max_volume_space)  # 边界上限: 51.2 51.2 3
        min_bound = np.asarray(self.min_volume_space)  # 边界下限: -51.2 -51.2 -5
        
        crop_range = max_bound - min_bound             # 计算物理跨度
        cur_grid_size = self.grid_size                 # 目标网格分辨率 (如 200, 200, 16)
        # 计算每个格子的物理间隔大小
        intervals = crop_range / (cur_grid_size - 1)   

        if (intervals == 0).any(): 
            print("Zero interval!")

        # 将点云裁剪在规定范围内，并计算其所在的连续浮点索引
        grid_ind_float = (np.clip(xyz, min_bound, max_bound) - min_bound) / intervals
        # 向下取整，得到该点所属的整数 Voxel 索引
        grid_ind = np.floor(grid_ind_float).astype(np.int)

        # 【步骤 4】高性能标签聚合：生成稠密语义体素图
        # 初始化一个全是 fill_label 的空体素网格
        processed_label = np.ones(self.grid_size, dtype=np.uint8) * self.fill_label
        # 将网格索引和语义标签拼接在一起
        label_voxel_pair = np.concatenate([grid_ind, labels], axis=1)
        # 按照空间坐标进行排序，以便 Numba 加速聚合
        label_voxel_pair = label_voxel_pair[np.lexsort((grid_ind[:, 0], grid_ind[:, 1], grid_ind[:, 2])), :]
        # 调用实时编译函数处理一格多点情况：通过投票决定该 Voxel 最终标签
        processed_label = nb_process_label(np.copy(processed_label), label_voxel_pair)
        
        # 构建返回元组
        data_tuple = (imgs, img_metas, processed_label)
        # 附加原始点索引和点标签用于辅助监督
        data_tuple += (grid_ind, labels)

        return data_tuple

# 利用 Numba JIT 实现高性能循环：将排好序的点标签填充进稠密体素
@nb.jit('u1[:,:,:](u1[:,:,:],i8[:,:])', nopython=True, cache=True, parallel=False)
def nb_process_label(processed_label, sorted_label_voxel_pair):
    label_size = 256 # 假设 nuScenes 总标签数上限
    counter = np.zeros((label_size,), dtype=np.uint16) # 用于统计单格内类别的计数器
    counter[sorted_label_voxel_pair[0, 3]] = 1
    cur_sear_ind = sorted_label_voxel_pair[0, :3] # 当前追踪的网格位置
    
    # 高效遍历所有点标签对
    for i in range(1, sorted_label_voxel_pair.shape[0]):
        cur_ind = sorted_label_voxel_pair[i, :3]
        # 如果检测到进入了一个新的网格位置
        if not np.all(np.equal(cur_ind, cur_sear_ind)):
            # 将上一个网格内出现次数最多的类别填入该 Voxel
            processed_label[cur_sear_ind[0], cur_sear_ind[1], cur_sear_ind[2]] = np.argmax(counter)
            counter = np.zeros((label_size,), dtype=np.uint16) # 重置计数器
            cur_sear_ind = cur_ind
        # 在当前网格的计数器中累加类别
        counter[sorted_label_voxel_pair[i, 3]] += 1
    
    # 填入最后一个网格的结果
    processed_label[cur_sear_ind[0], cur_sear_ind[1], cur_sear_ind[2]] = np.argmax(counter)
    return processed_label

# 【步骤 5】批处理组装：定制 Collate 函数打包变长数据
def custom_collate_fn(data):
    """
    将 DataLoader 采集到的样本列表打包为 PyTorch 张量批次
    """
    # 堆叠图像张量：(Batch, Cam, Channel, Height, Width)
    img2stack = np.stack([d[0] for d in data]).astype(np.float32)
    meta2stack = [d[1] for d in data] # 元数据由于字段复杂，保持为列表
    # 堆叠稠密体素真值图
    label2stack = np.stack([d[2] for d in data]).astype(np.int)
    # 堆叠原始网格索引
    grid_ind_stack = np.stack([d[3] for d in data]).astype(np.float)
    # 堆叠原始点云标签
    point_label = np.stack([d[4] for d in data]).astype(np.int)
    
    # 转换为 PyTorch Tensor 并返回
    return torch.from_numpy(img2stack), \
        meta2stack, \
        torch.from_numpy(label2stack), \
        torch.from_numpy(grid_ind_stack), \
        torch.from_numpy(point_label)