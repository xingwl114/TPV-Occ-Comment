import os
import numpy as np
from torch.utils import data
import yaml
import pickle
from mmcv.image.io import imread

class ImagePoint_NuScenes(data.Dataset):
    """
    针对 nuScenes 数据集的图像+点云数据加载器类
    主要用于为 TPVFormer 的点查询（Point Query）和稀疏监督提供数据支撑
    """
    def __init__(self, data_path, imageset='train', label_mapping="nuscenes.yaml", nusc=None):
        # 【步骤 1】初始化环境：读取索引文件与标签映射规则
        # 打开存储 nuScenes 样本信息的 pkl 文件
        with open(imageset, 'rb') as f:
            data = pickle.load(f)

        # 读取语义类别映射表，用于统一原始标签类别
        with open(label_mapping, 'r') as stream:
            nuscenesyaml = yaml.safe_load(stream)
        self.learning_map = nuscenesyaml['learning_map'] # 映射字典

        self.nusc_infos = data['infos'] # 获取所有的样本详情列表
        self.data_path = data_path      # 设置数据集所在的根路径
        self.nusc = nusc                # 存储官方 nuScenes API 实例以便动态查询

    def __len__(self):
        '返回数据集的总样本数量'
        return len(self.nusc_infos)

    def __getitem__(self, index):
        # 【步骤 2】获取单帧数据索引详情
        info = self.nusc_infos[index]
        # 调用 get_data_info 获取图像路径及计算好的投影矩阵
        imgs_info = self.get_data_info(info)
        
        img_metas = {
            'lidar2img': imgs_info['lidar2img'], # 存储 3D 到 2D 的投影变换矩阵
        }

        # 【步骤 4】读取 6 路环视摄像头图像
        imgs = []
        for filename in imgs_info['img_filename']:
            imgs.append(
                # 读取图像，'unchanged' 保持原始通道，转为 float32 方便后续归一化
                imread(filename, 'unchanged').astype(np.float32)
            )

        # 【步骤 5】读取雷达点云语义标签 (lidarseg)
        # 通过 nuScenes API 锁定当前样本对应的顶部雷达数据 Token
        lidar_sd_token = self.nusc.get('sample', info['token'])['data']['LIDAR_TOP']
        # 拼接 lidarseg 标签文件的完整磁盘路径
        lidarseg_labels_filename = os.path.join(self.data_path, self.nusc.get('lidarseg', lidar_sd_token)['filename'])
        # 从 .bin 文件读取 uint8 类型的标签，并形状化为列向量
        points_label = np.fromfile(lidarseg_labels_filename, dtype=np.uint8).reshape([-1, 1])
        # 使用学习映射表将官方原始标签（如 31 类）重映射为模型需要的类别（如 16 类）
        points_label = np.vectorize(self.learning_map.__getitem__)(points_label)
        
        # 【步骤 4.1】读取原始 LiDAR 点云文件
        lidar_path = info['lidar_path']        
        # nuScenes 原始点云为 (x, y, z, intensity, ring)，这里读取全部 5 维特征
        points = np.fromfile(lidar_path, dtype=np.float32, count=-1).reshape([-1, 5])

        # 返回格式：(图像列表, 投影矩阵元数据, 3D坐标点(x,y,z), 对应的语义标签)
        data_tuple = (imgs, img_metas, points[:, :3], points_label.astype(np.uint8))
        return data_tuple
    
    def get_data_info(self, info):
        """
        根据给定的索引信息计算几何投影矩阵并提取文件路径
        """
        # 初始化基础信息字典
        input_dict = dict(
            sample_idx=info['token'],               # 样本唯一标识
            pts_filename=info['lidar_path'],       # 雷达点云路径
            sweeps=info['sweeps'],                 # 时序非关键帧信息
            ego2global_translation=info['ego2global_translation'], # 自车坐标系到全局坐标系的位移
            ego2global_rotation=info['ego2global_rotation'],       # 自车坐标系到全局坐标系的旋转
        )

        image_paths = []
        lidar2img_rts = [] # 存储雷达到各个摄像头的投影矩阵
        lidar2cam_rts = []
        cam_intrinsics = []
        
        # 【步骤 3】几何变换核心计算：遍历 6 个摄像头（前、后、左前、右前、左后、右后）
        for cam_type, cam_info in info['cams'].items():
            image_paths.append(cam_info['data_path']) # 存储每张图片的路径
            
            # 1. 计算雷达坐标系到相机坐标系的旋转矩阵 (R)
            # 对 sensor2lidar 矩阵求逆，得到 lidar2sensor 旋转
            lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
            # 2. 计算雷达坐标系到相机坐标系的平移向量 (T)
            lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
            
            # 构建 4x4 的外参变换矩阵 (Extrinsic Matrix)
            lidar2cam_rt = np.eye(4)
            lidar2cam_rt[:3, :3] = lidar2cam_r.T # 填入旋转部分
            lidar2cam_rt[3, :3] = -lidar2cam_t    # 填入平移部分
            
            # 3. 处理相机内参 (Intrinsic Matrix)
            intrinsic = cam_info['cam_intrinsic']
            viewpad = np.eye(4)
            # 将 3x3 内参嵌入 4x4 矩阵，方便齐次坐标运算
            viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
            
            # 4. 融合内外参：得到最终的 lidar2img 矩阵
            # 计算逻辑：图像坐标 = 内参 * 外参 * 雷达点坐标
            lidar2img_rt = (viewpad @ lidar2cam_rt.T)
            lidar2img_rts.append(lidar2img_rt)

            cam_intrinsics.append(viewpad)
            lidar2cam_rts.append(lidar2cam_rt.T)

        # 更新输入字典，存入路径和几何矩阵
        input_dict.update(
            dict(
                img_filename=image_paths,
                lidar2img=lidar2img_rts,
                cam_intrinsic=cam_intrinsics,
                lidar2cam=lidar2cam_rts,
            ))

        return input_dict
    

def get_nuScenes_label_name(label_mapping):
    """
    解析配置文件，获取语义类别的数字与其对应名称的字典
    """
    with open(label_mapping, 'r') as stream:
        nuScenesyaml = yaml.safe_load(stream)
    nuScenes_label_name = dict()
    # 按照学习映射表的键值顺序反向构建名称索引
    for i in sorted(list(nuScenesyaml['learning_map'].keys()))[::-1]:
        val_ = nuScenesyaml['learning_map'][i]
        # 建立映射：学习后的 ID -> 16 类标准下的语义名称
        nuScenes_label_name[val_] = nuScenesyaml['labels_16'][val_]

    return nuScenes_label_name