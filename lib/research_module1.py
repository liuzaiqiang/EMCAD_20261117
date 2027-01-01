"""Coarse context correction on the encoder's native 1/32 grid."""
import torch
from torch import nn
import torch.nn.functional as F


class PlaneGuard(nn.Module):
    """B×C×H×W → B×C×H×W. Project to width channels for the contextual operator."""

    def __init__(self, channels: int, width: int, gain: float, scale: float):
        super().__init__()
        if channels < 1 or not 2 <= width <= 128 or not 0 < gain <= 1 or not 0.05 <= scale <= 20:
            raise ValueError("Invalid module1 channels, width, gain or scale")
        self.channels = channels
        self.gain = gain
        self.scale = scale
        self.reduce = nn.Conv2d(channels, width, 1)
        self.expand = nn.Conv2d(width, channels, 1, bias=False)
        # 小幅非零初始化，保留主路信号并允许首步梯度进入上下文算子。
        nn.init.normal_(self.expand.weight, std=0.01 / width ** 0.5)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1] != self.channels or min(features.shape[-2:]) < 1:
            raise ValueError(f"Expected B×{self.channels}×H×W coarse feature tensor")
        projected = self.reduce(features)
        # 归一化、统计与矩阵乘法统一用 float32，兼容半精度训练。
        with torch.autocast(device_type=features.device.type, enabled=False):
            residual = self.context(projected.float()).tanh()
        return features + self.gain * self.expand(residual.to(projected.dtype)).to(features.dtype)

    def context(self, z: torch.Tensor) -> torch.Tensor:
        t = self.scale
        # 在归一化坐标拟合每通道斜坡，仅在局部符合平面假设处消除斜坡
        h,w = z.shape[-2:]
        def axis(n):
            return (torch.arange(n,device=z.device,dtype=z.dtype)-(n-1)/2) / n
        x,y = axis(w),axis(h)[:,None]
        v = z-z.mean((2,3),True)
        slope = sum((v*u).mean((2,3),True)*u/u.square().mean().clamp_min(1e-6) for u in (x,y))
        return -slope * torch.exp(-(v-slope).abs()/t)


Module1 = PlaneGuard
