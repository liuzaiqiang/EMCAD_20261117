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
        self.assign = nn.Conv2d(channels, width, 1)
        self.residual = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        nn.init.ones_(self.residual.weight)

    def forward(self, x):
        # 留一原型：当前像素不作为其自身区域证据。
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("module1 expects BCHW with configured channels")
        if x.shape[-2] * x.shape[-1] == 1:
            return x
        q = self.assign(x).float().flatten(2).softmax(dim=1)
        v = x.float().flatten(2)
        sums = torch.bmm(q, v.transpose(1, 2))
        weights = q / (q.sum(2, keepdim=True) - q).clamp_min(1e-4)
        context = torch.bmm(sums.transpose(1, 2), weights) - v * (weights * q).sum(1, keepdim=True)
        delta = (context - v).reshape_as(x).to(x.dtype)
        return x + self.gain * self.residual(delta)
