"""261212 research candidate: final-head logit residual on native grid."""
import torch
from torch import nn
import torch.nn.functional as F


def probability(p):
    return p.sigmoid() if p.shape[1] == 1 else p.softmax(dim=1)


def uncertainty(p):
    q = probability(p)
    return 4 * q * (1 - q)


class Module2(nn.Module):
    def __init__(self, channels, classes, window=3, gain=0.1):
        super().__init__()
        if channels < 1 or classes < 1 or window not in (3, 5, 7, 9) or not 0 < gain <= 1:
            raise ValueError("invalid module2 configuration")
        self.channels, self.classes, self.window, self.gain = channels, classes, window, gain
        self.evidence = nn.Conv2d(channels, classes-1 if classes > 1 else classes, 1)
        nn.init.normal_(self.evidence.weight, std=0.02)
        nn.init.zeros_(self.evidence.bias)

    def check(self, x, logits):
        if x.ndim != 4 or logits.ndim != 4 or x.shape[1] != self.channels or logits.shape[1] != self.classes or x.shape[0] != logits.shape[0] or x.shape[-2:] != logits.shape[-2:]:
            raise ValueError("module2 expects matching native feature/logit grids")

    def average(self, x):
        return F.avg_pool2d(x, self.window, stride=1, padding=self.window//2, count_include_pad=False)

    def forward(self, x, logits):
        # 远端离群：排除当前位置的轴向证据，并检查局部占据率。
        self.check(x, logits)
        q = probability(logits.float())
        if self.classes > 1:
            q = q[:, 1:]
        h, w = q.shape[-2:]
        row = (q.sum(3, keepdim=True) - q) / max(w-1, 1) if w > 1 else q
        col = (q.sum(2, keepdim=True) - q) / max(h-1, 1) if h > 1 else q
        total = F.avg_pool2d(q, self.window, stride=1, padding=self.window//2) * self.window**2
        count = F.avg_pool2d(torch.ones_like(q[:, :1]), self.window, stride=1, padding=self.window//2) * self.window**2
        local = ((total-q) / (count-1).clamp_min(1)).clamp_min(0)
        support = torch.maximum((row.clamp_min(0) * col.clamp_min(0) + 1e-8).sqrt(), local)
        prior = q.mean((2, 3), keepdim=True).clamp_min(1e-4)
        deficit = (1 - support/prior).clamp(0, 1)
        delta = -q * deficit * self.evidence(x).float().sigmoid()
        if self.classes > 1:
            delta = torch.cat((torch.zeros_like(delta[:, :1]), delta), dim=1)
        return logits + (self.gain * delta).to(logits.dtype)
