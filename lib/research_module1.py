"""261212 research candidate: regional feature residual (B,C,H,W)."""
import torch
from torch import nn
import torch.nn.functional as F


class Module1(nn.Module):
    def __init__(self, channels, width=4, gain=0.1):
        super().__init__()
        if channels < 1 or not 2 <= width <= 16 or not 0 < gain <= 1:
            raise ValueError("invalid module1 configuration")
        self.channels, self.width, self.gain = channels, width, gain
        self.residual = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        nn.init.ones_(self.residual.weight)

    def forward(self, x):
        # 区域方差带：只校正与区域统计相容的像素，保留离群细节。
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("module1 expects BCHW with configured channels")
        v = x.float()
        size = (min(self.width, x.shape[-2]), min(self.width, x.shape[-1]))
        mean = F.adaptive_avg_pool2d(v, size)
        std = (F.adaptive_avg_pool2d(v.square(), size) - mean.square()).clamp_min(0).add(1e-4).sqrt()
        mean = F.interpolate(mean, size=x.shape[-2:], mode="bilinear", align_corners=False)
        std = F.interpolate(std, size=x.shape[-2:], mode="bilinear", align_corners=False)
        d = mean - v
        delta = d * torch.exp(-d.abs() / std)
        return x + self.gain * self.residual(delta.to(x.dtype))
