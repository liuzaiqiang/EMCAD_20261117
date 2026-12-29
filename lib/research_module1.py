"""Coarse context correction on the encoder's native 1/32 grid."""
import torch
from torch import nn
import torch.nn.functional as F


class CorrelationDiffusion(nn.Module):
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

    def context(self, z):
        # 两次传播的方向一致时才接受长程上下文，减少只出现一跳的纹理匹配。
        batch, width, height, columns = z.shape
        tokens = z.flatten(2).transpose(1, 2)
        count = tokens.shape[1]
        if count == 1:
            return z * 0
        keys = F.normalize(tokens - tokens.mean(1, keepdim=True), dim=-1)
        ids = torch.arange(count, device=z.device)
        similarity = (keys @ keys.transpose(1, 2)) / self.scale
        transition = similarity.masked_fill(ids[:, None] == ids, float("-inf")).softmax(dim=-1)
        first = transition @ tokens
        second = transition @ first
        agreement = F.cosine_similarity(first - tokens, second - tokens, dim=-1).clamp_min(0)
        return ((second - tokens) * agreement.unsqueeze(-1)).transpose(1, 2).reshape(
            batch, width, height, columns)


Module1 = CorrelationDiffusion
