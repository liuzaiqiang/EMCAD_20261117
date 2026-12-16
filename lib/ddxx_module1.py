"""研究候选：跨层通道协方差传输。不是已有论文的官方复现。"""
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
        # 用粗/细投影的交叉协方差建立通道传输矩阵，不做空间注意力。
        v = F.avg_pool2d(f,2,2).flatten(2)
        k = c.flatten(2)
        v = F.normalize(v-v.mean(2,keepdim=True),dim=2,eps=self.eps)
        k = F.normalize(k-k.mean(2,keepdim=True),dim=2,eps=self.eps)
        transport = torch.softmax(torch.bmm(v,k.transpose(1,2)),dim=-1)
        rec = torch.bmm(transport,c.flatten(2)).reshape_as(c)
        delta = up(rec)-up(F.avg_pool2d(f,2,2))
        return x1 + self.gain * self.out(torch.tanh(delta))
