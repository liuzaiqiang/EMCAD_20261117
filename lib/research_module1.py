"""Coarse context correction on the encoder's native 1/32 grid."""
import torch
from torch import nn
import torch.nn.functional as F


class CrossFittedPrototypes(nn.Module):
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
        self.assignment = nn.Conv2d(width, width, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1] != self.channels or min(features.shape[-2:]) < 1:
            raise ValueError(f"Expected B×{self.channels}×H×W coarse feature tensor")
        projected = self.reduce(features)
        # 归一化、统计与矩阵乘法统一用 float32，兼容半精度训练。
        with torch.autocast(device_type=features.device.type, enabled=False):
            residual = self.context(projected.float()).tanh()
        return features + self.gain * self.expand(residual.to(projected.dtype)).to(features.dtype)

    def context(self, z):
        # 交替格点提供原型支持。被修正格点可查询另一组，但无法写入那组原型。
        batch, width, height, columns = z.shape
        tokens = z.flatten(2).transpose(1, 2)
        if height * columns == 1:
            return z * 0
        scores = self.assignment(z.to(self.assignment.weight.dtype)).float().flatten(2).transpose(1, 2)
        responsibility = (scores / self.scale).softmax(dim=-1)
        parity = (torch.arange(height, device=z.device)[:, None] +
                  torch.arange(columns, device=z.device)[None, :]).reshape(1, -1, 1) % 2
        odd = parity.bool()
        even_weight = responsibility * (~odd)
        odd_weight = responsibility * odd
        even_proto = even_weight.transpose(1, 2) @ tokens / even_weight.sum(1).unsqueeze(-1).clamp_min(1e-6)
        odd_proto = odd_weight.transpose(1, 2) @ tokens / odd_weight.sum(1).unsqueeze(-1).clamp_min(1e-6)
        peer = torch.where(odd, responsibility @ even_proto, responsibility @ odd_proto)
        return (peer - tokens).transpose(1, 2).reshape(batch, width, height, columns)


Module1 = CrossFittedPrototypes
