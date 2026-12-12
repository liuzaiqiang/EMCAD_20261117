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
        rank = min(width, channels)
        self.project = nn.Conv2d(channels, rank, 1, bias=False)
        self.restore = nn.Conv2d(rank, channels, 1, bias=False)

    def forward(self, x):
        # 轴向交互：从两条边缘化统计中消除公共均值，再建模乘积残差。
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("module1 expects BCHW with configured channels")
        z = self.project(x)
        v = z.float()
        mean = v.mean((2, 3), keepdim=True)
        std = ((v - mean).square().mean((2, 3), keepdim=True) + 1e-4).sqrt()
        row = (v.mean(3, keepdim=True) - mean) / std
        col = (v.mean(2, keepdim=True) - mean) / std
        delta = torch.tanh(row * col) * std
        return x + self.gain * self.restore(delta.to(z.dtype))
