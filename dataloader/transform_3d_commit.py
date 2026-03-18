import numpy as np
from numpy import random
import mmcv
from mmseg.datasets.builder import PIPELINES
from mmcv.parallel import DataContainer as DC

@PIPELINES.register_module()
class PadMultiViewImage(object):
    """
    对多视角图像进行填充。
    支持两种模式：(1) 填充至固定尺寸；(2) 填充至某个数的最小倍数。
    """

    def __init__(self, size=None, size_divisor=None, pad_val=0):
        # 【步骤 1】参数初始化：确定填充的目标尺寸或除数
        self.size = size                  # 固定填充的目标大小 (h, w)
        self.size_divisor = size_divisor  # 填充后的尺寸必须能被该值整除
        self.pad_val = pad_val            # 填充所使用的像素值，默认为0
        # 强制约束：size 和 size_divisor 必须且只能设置其中一个
        assert size is not None or size_divisor is not None
        assert size is None or size_divisor is None

    def _pad_img(self, results):
        """执行具体的填充逻辑"""
        # 【步骤 2】执行填充：遍历多视角图像列表进行处理
        if self.size is not None:
            # 模式 1：填充到固定形状
            padded_img = [mmcv.impad(
                img, shape=self.size, pad_val=self.pad_val) for img in results['img']]
        elif self.size_divisor is not None:
            # 模式 2：填充到指定除数的倍数（常用，如 32 的倍数）
            padded_img = [mmcv.impad_to_multiple(
                img, self.size_divisor, pad_val=self.pad_val) for img in results['img']]
        
        # 【步骤 3】更新结果元数据：记录填充前后的形状差异
        results['ori_shape'] = [img.shape for img in results['img']]      # 填充前的原始形状
        results['img'] = padded_img                                       # 替换为填充后的图像
        results['img_shape'] = [img.shape for img in padded_img]          # 更新当前形状
        results['pad_shape'] = [img.shape for img in padded_img]          # 记录填充形状
        results['pad_fixed_size'] = self.size
        results['pad_size_divisor'] = self.size_divisor

    def __call__(self, results):
        """算子调用入口"""
        self._pad_img(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.size}, '
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str


@PIPELINES.register_module()
class NormalizeMultiviewImage(object):
    """
    多视角图像归一化。
    """

    def __init__(self, mean, std, to_rgb=True):
        # 【步骤 1】初始化归一化参数：均值、标准差及颜色空间转换标志
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb


    def __call__(self, results):
        """执行归一化算子"""
        # 【步骤 2】逐图处理：遍历所有视图应用 mmcv 的归一化函数
        results['img'] = [mmcv.imnormalize(img, self.mean, self.std, self.to_rgb) for img in results['img']]
        # 【步骤 3】存储归一化配置：供后续逆转换或检查使用
        results['img_norm_cfg'] = dict(
            mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str


@PIPELINES.register_module()
class PhotoMetricDistortionMultiViewImage:
    """
    对多视角图像应用光影畸变增强。
    包含亮度、对比度、饱和度、色相的随机扰动及通道随机交换。
    """

    def __init__(self,
                 brightness_delta=32,
                 contrast_range=(0.5, 1.5),
                 saturation_range=(0.5, 1.5),
                 hue_delta=18):
        # 【步骤 1】设定各项畸变的扰动范围
        self.brightness_delta = brightness_delta       # 亮度变化偏差
        self.contrast_lower, self.contrast_upper = contrast_range     # 对比度范围
        self.saturation_lower, self.saturation_upper = saturation_range # 饱和度范围
        self.hue_delta = hue_delta                     # 色相偏移偏差

    def __call__(self, results):
        """应用光度增强逻辑"""
        imgs = results['img']
        new_imgs = []
        # 【步骤 2】循环处理：由于多视角，每张图的扰动是独立且随机的
        for img in imgs:
            # 强制要求输入为 float32 类型，否则无法进行线性加减运算
            assert img.dtype == np.float32, \
                'PhotoMetricDistortion needs the input image of dtype np.float32,'\
                ' please set "to_float32=True" in "LoadImageFromFile" pipeline'
            
            # 【步骤 3】随机亮度增强：50% 概率触发
            if random.randint(2):
                delta = random.uniform(-self.brightness_delta,
                                    self.brightness_delta)
                img += delta

            # 【步骤 4】随机对比度增强（第一种模式）：控制是在 HSV 转换前还是后处理
            mode = random.randint(2)
            if mode == 1:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            # 【步骤 5】HSV 空间变换：在色彩空间中调整饱和度与色相
            img = mmcv.bgr2hsv(img)

            # 随机饱和度调整
            if random.randint(2):
                img[..., 1] *= random.uniform(self.saturation_lower,
                                            self.saturation_upper)

            # 随机色相调整：范围 0-360 度循环
            if random.randint(2):
                img[..., 0] += random.uniform(-self.hue_delta, self.hue_delta)
                img[..., 0][img[..., 0] > 360] -= 360
                img[..., 0][img[..., 0] < 0] += 360

            # 转换回 BGR 空间
            img = mmcv.hsv2bgr(img)

            # 【步骤 6】随机对比度增强（第二种模式）：若模式0则在最后处理
            if mode == 0:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            # 【步骤 7】通道随机交换：打乱 BGR 的顺序，增强模型对颜色扰动的抗性
            if random.randint(2):
                img = img[..., random.permutation(3)]
            new_imgs.append(img)
            
        results['img'] = new_imgs
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(\nbrightness_delta={self.brightness_delta},\n'
        repr_str += 'contrast_range='
        repr_str += f'{(self.contrast_lower, self.contrast_upper)},\n'
        repr_str += 'saturation_range='
        repr_str += f'{(self.saturation_lower, self.saturation_upper)},\n'
        repr_str += f'hue_delta={self.hue_delta})'
        return repr_str



@PIPELINES.register_module()
class CustomCollect3D(object):
    """
    多视角 3D 任务专用数据收集算子。
    将分散的数据聚合到最终传递给网络的字典中，并处理元数据容器封装。
    """

    def __init__(self,
                 keys,
                 meta_keys=('filename', 'ori_shape', 'img_shape', 'lidar2img',
                            'depth2img', 'cam2img', 'pad_shape',
                            'scale_factor', 'flip', 'pcd_horizontal_flip',
                            'pcd_vertical_flip', 'box_mode_3d', 'box_type_3d',
                            'img_norm_cfg', 'pcd_trans', 'sample_idx', 'prev_idx', 'next_idx',
                            'pcd_scale_factor', 'pcd_rotation', 'pts_filename',
                            'transformation_3d_flow', 'scene_token',
                            'can_bus',
                            )):
        # 【步骤 1】配置需要收集的主数据键(keys)和元数据键(meta_keys)
        self.keys = keys
        self.meta_keys = meta_keys

    def __call__(self, results):
        """执行收集与封装逻辑"""
       
        data = {}
        img_metas = {}
      
        # 【步骤 2】元数据封装：提取指定的元数据并放入 img_metas 字典
        for key in self.meta_keys:
            if key in results:
                img_metas[key] = results[key]

        # 【步骤 3】结构化包装：使用 DataContainer 包装元数据，标记其只需留在 CPU
        data['img_metas'] = DC(img_metas, cpu_only=True)
        # 【步骤 4】主数据添加：将模型真正训练用的张量（如 img, gt_labels）存入 data
        for key in self.keys:
            data[key] = results[key]
        return data

    def __repr__(self):
        """返回模块的描述字符串"""
        return self.__class__.__name__ + \
            f'(keys={self.keys}, meta_keys={self.meta_keys})'



@PIPELINES.register_module()
class RandomScaleImageMultiViewImage(object):
    """
    多视角图像随机尺度缩放。
    注意：此操作必须同步更新 lidar2img 投影矩阵。
    """

    def __init__(self, scales=[]):
        # 【步骤 1】初始化缩放候选列表
        self.scales = scales
        assert len(self.scales)==1 # 当前实现通常指定单一缩放因子或单一维度的候选

    def __call__(self, results):
        """执行随机缩放逻辑"""
        # 【步骤 2】确定随机缩放因子
        rand_ind = np.random.permutation(range(len(self.scales)))[0]
        rand_scale = self.scales[rand_ind]

        # 【步骤 3】计算缩放后的像素尺寸
        y_size = [int(img.shape[0] * rand_scale) for img in results['img']]
        x_size = [int(img.shape[1] * rand_scale) for img in results['img']]
        
        # 【步骤 4】构建几何缩放矩阵：用于修正 lidar 到图像的投影变换
        scale_factor = np.eye(4)
        scale_factor[0, 0] *= rand_scale   # 修正 x 方向投影
        scale_factor[1, 1] *= rand_scale   # 修正 y 方向投影
        
        # 【步骤 5】执行物理缩放：遍历多视角图像执行 imresize
        results['img'] = [mmcv.imresize(img, (x_size[idx], y_size[idx]), return_scale=False) for idx, img in
                          enumerate(results['img'])]
        
        # 【步骤 6】关键：几何对齐修正。由于图像变了，雷达点到像素的映射矩阵必须乘上缩放因子
        lidar2img = [scale_factor @ l2i for l2i in results['lidar2img']]
        results['lidar2img'] = lidar2img
        
        # 【步骤 7】更新图像形状元数据
        results['img_shape'] = [img.shape for img in results['img']]
        results['ori_shape'] = [img.shape for img in results['img']]

        return results


    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.scales}, '
        return repr_str