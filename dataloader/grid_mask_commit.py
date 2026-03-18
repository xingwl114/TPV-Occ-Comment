import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from mmcv.runner import force_fp32, auto_fp16

class Grid(object):
    """
    CPU端使用的GridMask实现，通常集成在DataLoader的Pipeline中
    """
    def __init__(self, use_h, use_w, rotate = 1, offset=False, ratio = 0.5, mode=0, prob = 1.):
        # 【步骤 1】参数初始化：配置增强行为的核心属性
        self.use_h = use_h        # 是否启用水平方向遮挡
        self.use_w = use_w        # 是否启用垂直方向遮挡
        self.rotate = rotate      # 随机旋转的最大角度范围
        self.offset = offset      # 是否开启偏移模式（用噪声填充而非置零）
        self.ratio = ratio        # 遮挡条宽度与网格单元大小的比例
        self.mode = mode          # 掩码模式：0为保留背景遮住网格，1为翻转
        self.st_prob = prob       # 初始触发概率上限
        self.prob = prob          # 当前实际执行概率

    def set_prob(self, epoch, max_epoch):
        # 【步骤 2】动态概率更新：随训练进程线性增加增强强度
        self.prob = self.st_prob * epoch / max_epoch

    def __call__(self, img, label):
        # 概率判定：若随机值大于当前概率，则跳过增强直接返回
        if np.random.rand() > self.prob:
            return img, label
        
        # 获取输入图像的高(h)和宽(w)
        h = img.size(1)
        w = img.size(2)
        self.d1 = 2               # 定义网格单元的最小尺寸
        self.d2 = min(h, w)       # 定义网格单元的最大尺寸
        hh = int(1.5*h)           # 创建1.5倍大的画布以防旋转后出现黑边
        ww = int(1.5*w)
        
        # 【步骤 3】网格掩码生成：随机计算几何参数
        d = np.random.randint(self.d1, self.d2) # 随机选定网格单元的大小
        if self.ratio == 1:
            self.l = np.random.randint(1, d)    # 若比例为1，随机选定遮挡宽度
        else:
            # 否则根据预设比例计算宽度，确保宽度在[1, d-1]之间
            self.l = min(max(int(d*self.ratio+0.5),1),d-1)
            
        mask = np.ones((hh, ww), np.float32)    # 初始化全1的空白画布
        st_h = np.random.randint(d)             # 随机选定水平起始偏移
        st_w = np.random.randint(d)             # 随机选定垂直起始偏移
        
        if self.use_h:
            # 在水平方向上循环绘制遮挡条
            for i in range(hh//d):
                s = d*i + st_h                  # 起始坐标
                t = min(s+self.l, hh)           # 终止坐标
                mask[s:t,:] *= 0                # 将该区域置0
        if self.use_w:
            # 在垂直方向上循环绘制遮挡条
            for i in range(ww//d):
                s = d*i + st_w                  # 起始坐标
                t = min(s+self.l, ww)           # 终止坐标
                mask[:,s:t] *= 0                # 将该区域置0
       
        # 【步骤 4】几何变换处理：随机旋转与中心裁剪
        r = np.random.randint(self.rotate)      # 随机获取旋转角度
        mask = Image.fromarray(np.uint8(mask))  # 转为PIL格式进行旋转
        mask = mask.rotate(r)                   # 执行旋转操作
        mask = np.asarray(mask)                 # 转回numpy数组
        # 从1.5倍画布中心裁剪出原始图像大小的掩码
        mask = mask[(hh-h)//2:(hh-h)//2+h, (ww-w)//2:(ww-w)//2+w]

        mask = torch.from_numpy(mask).float()   # 转为张量
        if self.mode == 1:
            mask = 1-mask                       # 若模式为1，反转掩码

        mask = mask.expand_as(img)              # 将掩码扩展至与原图通道数一致
        
        # 【步骤 5】数据融合应用：作用于输入数据
        if self.offset:
            # 偏移模式：在遮挡区域填充 [-1, 1] 之间的随机噪声
            offset = torch.from_numpy(2 * (np.random.rand(h,w) - 0.5)).float()
            offset = (1 - mask) * offset
            img = img * mask + offset
        else:
            # 标准模式：直接遮蔽（置零）
            img = img * mask 

        return img, label


class GridMask(nn.Module):
    """
    GPU端使用的GridMask模块，可作为网络层直接处理Feature Map
    """
    def __init__(self, use_h, use_w, rotate = 1, offset=False, ratio = 0.5, mode=0, prob = 1.):
        super(GridMask, self).__init__()
        # 【步骤 1】参数初始化
        self.use_h = use_h
        self.use_w = use_w
        self.rotate = rotate
        self.offset = offset
        self.ratio = ratio
        self.mode = mode
        self.st_prob = prob
        self.prob = prob
        self.fp16_enable = False # 显式标记FP16支持状态

    def set_prob(self, epoch, max_epoch):
        # 【步骤 2】动态概率更新
        self.prob = self.st_prob * epoch / max_epoch #+ 1.#0.5
        
    @auto_fp16() # MMCV装饰器：支持半精度自动转换
    def forward(self, x):
        # 判定：若非训练模式或概率未命中，则不进行任何操作
        if np.random.rand() > self.prob or not self.training:
            return x
        
        n,c,h,w = x.size()          # 获取Batch, Channel, Height, Width
        x = x.view(-1,h,w)          # 将Batch和Channel维度展开合并，统一处理
        hh = int(1.5*h)             # 1.5倍画布高度
        ww = int(1.5*w)             # 1.5倍画布宽度
        
        # 【步骤 3】网格掩码生成
        d = np.random.randint(2, h) # 随机单元大小
        self.l = min(max(int(d*self.ratio+0.5),1),d-1) # 计算遮挡条宽度
        mask = np.ones((hh, ww), np.float32)           # 初始化全1掩码
        st_h = np.random.randint(d)                    # 随机高度偏移
        st_w = np.random.randint(d)                    # 随机宽度偏移
        
        if self.use_h:
            for i in range(hh//d):
                s = d*i + st_h
                t = min(s+self.l, hh)
                mask[s:t,:] *= 0
        if self.use_w:
            for i in range(ww//d):
                s = d*i + st_w
                t = min(s+self.l, ww)
                mask[:,s:t] *= 0
       
        # 【步骤 4】几何变换处理
        r = np.random.randint(self.rotate)              # 随机旋转角度
        mask = Image.fromarray(np.uint8(mask))
        mask = mask.rotate(r)
        mask = np.array(mask)                           # 转换为数组
        # 中心裁剪，恢复原尺寸
        mask = mask[(hh-h)//2:(hh-h)//2+h, (ww-w)//2:(ww-w)//2+w]

        # 将掩码移动到显存(cuda)并对齐输入数据的类型(dtype)
        mask = torch.from_numpy(mask).to(x.dtype).cuda()
        
        if self.mode == 1:
            mask = 1-mask                               # 模式反转
        mask = mask.expand_as(x)                        # 扩展维度
        
        # 【步骤 5】数据融合应用
        if self.offset:
            # 偏移模式：将遮盖部分替换为随机值
            offset = torch.from_numpy(2 * (np.random.rand(h,w) - 0.5)).to(x.dtype).cuda()
            x = x * mask + offset * (1 - mask)
        else:
            # 普通模式：遮盖部分置0
            x = x * mask 
        
        # 返回时恢复原始的 (n, c, h, w) 形状
        return x.view(n,c,h,w)

if __name__ == '__main__':
    # 模块入口，通常不单独运行
    pass