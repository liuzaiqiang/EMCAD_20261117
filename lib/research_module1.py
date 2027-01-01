"""Coarse context correction on the encoder's native 1/32 grid."""
import torch
from torch import nn
import torch.nn.functional as F


class RankBridge(nn.Module):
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
        # 比较每个位置与全图的软秩和局部软秩，用两者差异刻画区域内弱对比
        u = z.flatten(2)
        rank = ((u.unsqueeze(-1)-u.unsqueeze(-2))/t).tanh().mean(-1).view_as(z)
        local = F.unfold(F.pad(z,(1,1,1,1),mode='replicate'),3).reshape(*z.shape[:2],9,*z.shape[-2:])
        return rank - ((z.unsqueeze(2)-local)/t).tanh().mean(2)


Module1 = RankBridge
