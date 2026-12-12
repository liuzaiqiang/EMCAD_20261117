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
        self.evidence = nn.Conv2d(channels, classes, 1)
        nn.init.normal_(self.evidence.weight, std=0.02)
        nn.init.zeros_(self.evidence.bias)

    def check(self, x, logits):
        if x.ndim != 4 or logits.ndim != 4 or x.shape[1] != self.channels or logits.shape[1] != self.classes or x.shape[0] != logits.shape[0] or x.shape[-2:] != logits.shape[-2:]:
            raise ValueError("module2 expects matching native feature/logit grids")

    def average(self, x):
        return F.avg_pool2d(x, self.window, stride=1, padding=self.window//2, count_include_pad=False)

    def forward(self, x, logits):
        # 一阶隐式等值线位移：无需坐标重采样，沿法向修正分类间隔。
        self.check(x, logits)
        p = logits.float()
        field = p if self.classes == 1 else p - (p.sum(1, keepdim=True)-p)/(self.classes-1)
        s = F.pad(self.average(field), (1, 1, 1, 1), mode="replicate")
        dx = (s[:, :, 1:-1, 2:] - s[:, :, 1:-1, :-2]) * 0.5
        dy = (s[:, :, 2:, 1:-1] - s[:, :, :-2, 1:-1]) * 0.5
        mag = (dx.square() + dy.square() + 1e-4).sqrt() - 0.01
        offset = torch.tanh(self.evidence(x).float())
        return logits + (self.gain * offset * mag * uncertainty(p)).to(logits.dtype)
