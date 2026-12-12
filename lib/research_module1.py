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
        # 低秩非对角协方差：排除自身相关，仅传播协同变化。
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("module1 expects BCHW with configured channels")
        z = self.project(x)
        v = z.float().flatten(2)
        v = v - v.mean(2, keepdim=True)
        std = (v.square().mean(2, keepdim=True) + 1e-4).sqrt()
        q = v / std
        r = q.shape[1]
        corr = torch.bmm(q, q.transpose(1, 2)) / q.shape[-1]
        corr = corr * (1 - torch.eye(r, device=x.device, dtype=corr.dtype))
        delta = (torch.bmm(corr, q) * std / max(r-1, 1)).reshape_as(z)
        return x + self.gain * self.restore(delta.to(z.dtype))
