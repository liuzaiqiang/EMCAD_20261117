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
        # 单头占据差：比较区域特征预测与当前分类概率的局部占据。
        self.check(x, logits)
        p = logits.float()
        local = self.average(probability(p))
        context = self.average(probability(self.evidence(x).float()))
        delta = (context-local) * uncertainty(p)
        return logits + (self.gain * delta).to(logits.dtype)
