"""Boundary correction on the final segmentation head's native 1/4 grid."""
import torch
from torch import nn
import torch.nn.functional as F


class ShellOdds(nn.Module):
    """Inputs B×K×H×W logits and B×C×H×W decoder features. Returns same-grid logits."""

    def __init__(self, channels: int, classes: int, width: int, gain: float, scale: float):
        super().__init__()
        if min(channels, classes) < 1 or not 2 <= width <= 128 or not 0 < gain <= 1 or not 0.05 <= scale <= 20:
            raise ValueError("Invalid module2 channels, classes, width, gain or scale")
        self.channels = channels
        self.classes = classes
        self.gain = gain
        self.scale = scale
        self.embed = nn.Conv2d(channels, width, 1)
        self.strength = nn.Conv2d(width, 1, 1)
        nn.init.normal_(self.strength.weight, std=0.01 / width ** 0.5)
        nn.init.constant_(self.strength.bias, -2.0)

    def forward(self, logits: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
        if (logits.ndim != 4 or detail.ndim != 4 or logits.shape[1] != self.classes
                or detail.shape[1] != self.channels or logits.shape[0] != detail.shape[0]
                or logits.shape[-2:] != detail.shape[-2:] or min(logits.shape[-2:]) < 1):
            raise ValueError("Expected co-registered BCHW logits and decoder features")
        embed = self.embed(detail).tanh()
        strength = self.strength(embed).sigmoid()
        with torch.autocast(device_type=logits.device.type, enabled=False):
            score = logits.float()
            # 多分类只校正类间差，保留每像素的公共 logit 偏置。
            if self.classes > 1:
                score = score - score.mean(dim=1, keepdim=True)
            delta = self.correction(score, embed.float()).tanh()
            if self.classes > 1:
                delta = delta - delta.mean(dim=1, keepdim=True)
        return logits + self.gain * strength.to(logits.dtype) * delta.to(logits.dtype)

    def correction(self, score: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        t = self.scale
        s = score
        # 排除池化窗外的无效位置，图像边缘按实际采样数归一。
        def avg(x, k=3):
            return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)
        # 内圈与外环分别估计软占比，以对数胜算差调整中心的不确定预测
        p = (s/t).sigmoid()
        def total(x,k):
            return F.avg_pool2d(x,k,1,k//2)*k*k
        n = torch.ones_like(p)
        mass = total(n,5)-total(n,3)
        outer = (total(p,5)-total(p,3))/mass.clamp_min(1)
        return (mass>0)*(torch.logit(avg(p),eps=1e-4)-torch.logit(outer,eps=1e-4))*p*(1-p)



Module2 = ShellOdds
