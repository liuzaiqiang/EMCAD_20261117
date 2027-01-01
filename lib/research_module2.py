"""Boundary correction on the final segmentation head's native 1/4 grid."""
import torch
from torch import nn
import torch.nn.functional as F


class LevelSpeed(nn.Module):
    """Inputs B×K×H×W logits and B×C×H×W decoder features. Returns same-grid logits."""

    def __init__(self, channels: int, classes: int, width: int, gain: float, scale: float):
        super().__init__()
        if min(channels, classes) < 1 or not 2 <= width <= 128 or not 0 < gain <= 1 or not 0.05 <= scale <= 20:
            raise ValueError("Invalid module2 channels, classes, width, gain or scale")
        self.channels = channels
        self.classes = classes
        self.gain = gain
        self.scale = scale
        self.embed = nn.Conv2d(channels, width, 1)
        self.strength = nn.Conv2d(width, 1, 1)
        nn.init.normal_(self.strength.weight, std=0.01 / width ** 0.5)
        nn.init.constant_(self.strength.bias, -2.0)

    def forward(self, logits: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
        if (logits.ndim != 4 or detail.ndim != 4 or logits.shape[1] != self.classes
                or detail.shape[1] != self.channels or logits.shape[0] != detail.shape[0]
                or logits.shape[-2:] != detail.shape[-2:] or min(logits.shape[-2:]) < 1):
            raise ValueError("Expected co-registered BCHW logits and decoder features")
        embed = self.embed(detail).tanh()
        strength = self.strength(embed).sigmoid()
        with torch.autocast(device_type=logits.device.type, enabled=False):
            score = logits.float()
            # 多分类只校正类间差，保留每像素的公共 logit 偏置。
            if self.classes > 1:
                score = score - score.mean(dim=1, keepdim=True)
            delta = self.correction(score, embed.float()).tanh()
            if self.classes > 1:
                delta = delta - delta.mean(dim=1, keepdim=True)
        return logits + self.gain * strength.to(logits.dtype) * delta.to(logits.dtype)

    def correction(self, score: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        t = self.scale
        s = score
        # 排除池化窗外的无效位置，图像边缘按实际采样数归一。
        def avg(x, k=3):
            return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)
        # 以归一化分数梯度散度估计曲率，用特征离散度制动法向速度
        def grad(x):
            p = F.pad(x,(1,1,1,1),mode='replicate')
            return (p[:,:,1:-1,2:]-p[:,:,1:-1,:-2])/2,(p[:,:,2:,1:-1]-p[:,:,:-2,1:-1])/2
        x,y = grad(s)
        norm = (x*x+y*y+1e-5).sqrt()
        curv = grad(x/norm)[0]+grad(y/norm)[1]
        stop = (avg(embedding.square())-avg(embedding).square()).clamp_min(0).mean(1,True)
        return norm*curv/(1+stop/t)



Module2 = LevelSpeed
