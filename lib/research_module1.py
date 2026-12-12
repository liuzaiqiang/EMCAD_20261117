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
        self.embedding = nn.Conv2d(channels, min(width, channels), 1, bias=False)
        self.residual = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        nn.init.ones_(self.residual.weight)

    def forward(self, x):
        # 粗粒度区域图：排除自环，仅学习其他区域的差异证据。
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("module1 expects BCHW with configured channels")
        size = (min(self.width, x.shape[-2]), min(self.width, x.shape[-1]))
        if size[0] * size[1] == 1:
            return x
        pooled = F.adaptive_avg_pool2d(x, size)
        q = F.normalize(self.embedding(pooled).float().flatten(2), dim=1, eps=1e-4)
        score = torch.bmm(q.transpose(1, 2), q)
        eye = torch.eye(score.shape[-1], device=x.device, dtype=torch.bool)
        weights = score.masked_fill(eye, float("-inf")).softmax(dim=-1)
        v = pooled.float().flatten(2)
        delta = (torch.bmm(v, weights.transpose(1, 2)) - v).reshape_as(pooled)
        delta = F.interpolate(delta, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x + self.gain * self.residual(delta.to(x.dtype))
