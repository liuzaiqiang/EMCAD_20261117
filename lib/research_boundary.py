"""方向轮廓恢复 (fxlkhf): MSCB 后的局部结构残差；原创候选实现，未验证新颖性。"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def _validate(channels, gain, window, eps):
    if channels < 1 or not -1.0 < gain < 1.0:
        raise ValueError("invalid channels or gain")
    if window < 3 or window % 2 != 1 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("window must be odd >= 3 and eps positive")


class BoundaryRefinement(nn.Module):
    """输入输出均为 B,C,H,W；保留原始解码特征并添加小幅修正。"""
    def __init__(self, channels, gain=0.1, window=3, eps=1e-4):
        super().__init__()
        _validate(channels, gain, window, eps)
        self.channels, self.window, self.eps = channels, window, eps
        self.guide = nn.Conv2d(channels, 1, 1, bias=False)
        self.mix = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        self.gain = nn.Parameter(torch.tensor(math.atanh(gain)))
        nn.init.constant_(self.guide.weight, 1.0 / channels)
        nn.init.ones_(self.mix.weight)

    def low(self, x, window=None):
        k = self.window if window is None else window
        return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)

    @staticmethod
    def neighbors(x):
        p = F.pad(x, (1, 1, 1, 1), mode="replicate")
        return p[:, :, 1:-1, :-2], p[:, :, 1:-1, 2:], p[:, :, :-2, 1:-1], p[:, :, 2:, 1:-1]

    def forward(self, x):
        if x.ndim != 4 or x.size(1) != self.channels:
            raise ValueError("boundary refinement expects BCHW with configured channels")
        guide = self.guide(x).float()
        # 梯度强的方向减少混合；沿轮廓切向聚合邻域特征。
        left, right, up, down = self.neighbors(x)
        gl, gr, gu, gd = self.neighbors(guide)
        gx = self.low((gr - gl).abs())
        gy = self.low((gd - gu).abs())
        denom = gx + gy + self.eps
        wx = ((gy + self.eps * 0.5) / denom).to(x.dtype)
        wy = ((gx + self.eps * 0.5) / denom).to(x.dtype)
        delta = wx * ((left + right) * 0.5 - x) + wy * ((up + down) * 0.5 - x)
        return x + self.gain.tanh().to(x.dtype) * self.mix(delta)
