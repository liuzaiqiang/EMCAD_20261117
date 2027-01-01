"""Coarse context correction on the encoder's native 1/32 grid."""
import torch
from torch import nn
import torch.nn.functional as F


class PathSplit(nn.Module):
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
        # 对行列分别累计两端到中心的前缀均值，按两向分歧加权选择可靠轴
        def path(x):
            n = torch.arange(1,x.size(-1)+1,device=x.device)
            a = x.cumsum(-1)/n
            b = (x.flip(-1).cumsum(-1)/n).flip(-1)
            return (a+b)/2-x, (a-b).abs()
        a,u = path(z)
        b,v = path(z.transpose(2,3))
        w = ((v.transpose(2,3)-u)/t).sigmoid()
        return w*a+(1-w)*b.transpose(2,3)


Module1 = PathSplit
