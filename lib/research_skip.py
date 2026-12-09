"""低频语义调节 (dpyytj): LGAG 后的有界残差恢复；原创候选实现，未验证新颖性。"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def _validate(channels, gain, window, eps):
    if channels < 1 or not -1.0 < gain < 1.0:
        raise ValueError("invalid channels or gain")
    if window < 3 or window % 2 != 1 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("window must be odd >= 3 and eps positive")


class SkipCorrection(nn.Module):
    """g, x, accepted: 同形状 B,C,H,W；返回校正后的跳连。"""
    def __init__(self, channels, gain=0.1, window=3, eps=1e-4):
        super().__init__()
        _validate(channels, gain, window, eps)
        self.channels, self.window, self.eps = channels, window, eps
        self.gproj = nn.Conv2d(channels, 1, 1, bias=False)
        self.xproj = nn.Conv2d(channels, 1, 1, bias=False)
        self.mix = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        self.gain = nn.Parameter(torch.tensor(math.atanh(gain)))
        nn.init.constant_(self.gproj.weight, 1.0 / channels)
        nn.init.constant_(self.xproj.weight, 1.0 / channels)
        nn.init.ones_(self.mix.weight)

    def low(self, x, window=None):
        k = self.window if window is None else window
        return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)

    @staticmethod
    def gradient(x):
        p = F.pad(x, (1, 1, 1, 1), mode="replicate")
        return (p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]) * 0.5, (p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1]) * 0.5

    def forward(self, g, x, accepted):
        if g.ndim != 4 or g.shape != x.shape or x.shape != accepted.shape or x.size(1) != self.channels:
            raise ValueError("skip correction expects identical BCHW shapes")
        # 只在低频语义一致时恢复被丢弃的高频分量，避免重复叠加低频语义。
        u, v = self.low(self.gproj(g).float()), self.low(self.xproj(x).float())
        gate = torch.exp(-(u - v).abs() / (u.abs() + v.abs() + self.eps))
        residual = x - accepted
        residual = residual - self.low(residual)
        # tanh 约束残差增益；无额外监督或目标标签输入。
        return accepted + self.gain.tanh().to(x.dtype) * gate.to(x.dtype) * self.mix(residual)
