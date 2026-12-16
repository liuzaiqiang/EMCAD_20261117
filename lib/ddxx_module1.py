"""研究候选：三尺度曲率约束。不是已有论文的官方复现。"""
import torch
from torch import nn
import torch.nn.functional as F

class Module1(nn.Module):
    """输入 x1/x2/x3: B,C_i,H_i,W_i；输出与 x1 同形状。"""
    def __init__(self, channels, width=8, gain=0.1, window=3, eps=0.01):
        super().__init__()
        self.channels = tuple(channels)
        self.gain, self.window, self.eps = gain, window, eps
        self.fine = nn.Conv2d(channels[0], width, 1, bias=False)
        self.coarse = nn.Conv2d(channels[1], width, 1, bias=False)
        self.deep = nn.Conv2d(channels[2], width, 1, bias=False)
        self.out = nn.Conv2d(width, channels[0], 1, bias=False)
        nn.init.normal_(self.out.weight, std=0.01)

    def pool(self, x):
        return F.avg_pool2d(x, self.window, stride=1, padding=self.window//2, count_include_pad=False)

    def forward(self, x1, x2, x3):
        for i, x in enumerate((x1,x2,x3)):
            if x.ndim != 4 or x.shape[1] != self.channels[i] or x.shape[0] != x1.shape[0]:
                raise ValueError("Module1 expects aligned encoder pyramid")
        if x1.shape[-2:] != tuple(2*d for d in x2.shape[-2:]) or x2.shape[-2:] != tuple(2*d for d in x3.shape[-2:]):
            raise ValueError("Module1 requires original exact 2x pyramid")
        # 在低维投影中计算统计，避免 C² 整通道开销。
        f = self.fine(x1)
        c = self.coarse(x2)
        up = lambda z: F.interpolate(z, size=f.shape[-2:], mode="bilinear", align_corners=False)
        # 三点尺度二阶差分；尺度轨迹弯曲处保留补偿，平稳处减弱。
        u = up(c)
        t = up(self.deep(x3))
        first = u-f
        second = t-u
        curvature = second-first
        agreement = (first*second).mean(1,keepdim=True)
        delta = curvature*torch.sigmoid(-agreement)
        return x1 + self.gain * self.out(torch.tanh(delta))
