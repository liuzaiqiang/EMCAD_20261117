"""Boundary correction on the final segmentation head's native 1/4 grid."""
import torch
from torch import nn
import torch.nn.functional as F


class LocalRivalPrototypes(nn.Module):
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

    def correction(self, score, embedding):
        # 利用排除中心的类别加权邻域统计，以外观竞争校正不确定位置。
        if self.classes == 1:
            foreground = (score / self.scale).sigmoid()
            posterior = torch.cat((1 - foreground, foreground), dim=1)
        else:
            posterior = (score / self.scale).softmax(1)
        pool = lambda x: F.avg_pool2d(x, 3, stride=1, padding=1) * 9
        support = (pool(posterior) - posterior).clamp_min(0)
        mean_gap = torch.zeros_like(posterior)
        # 按通道累积距离，避免构造 B×K×width×H×W 的中间张量。
        for vector in embedding.split(1, dim=1):
            weighted = posterior * vector
            prototype = (pool(weighted) - weighted) / support.clamp_min(1e-6)
            mean_gap = mean_gap + (prototype - vector).square()
        merit = -(mean_gap / embedding.shape[1]) * (support / (1 + support))
        ambiguity = 1 - posterior.amax(dim=1, keepdim=True)
        support_gate = (support > 0.05).all(dim=1, keepdim=True) if self.classes == 1 else (
            (support > 0.05).sum(dim=1, keepdim=True) >= 2)
        if self.classes == 1:
            return ambiguity * support_gate * (merit[:, 1:] - merit[:, :1]) / self.scale
        # 只与当前位置后验最大的对手比较，弱支持的第三类应少受牵连。
        top = posterior.topk(2, dim=1).indices
        top_merit = merit.gather(1, top)
        shifts = torch.cat((top_merit[:, :1] - top_merit[:, 1:], top_merit[:, 1:] - top_merit[:, :1]), dim=1)
        rivals_supported = (support.gather(1, top) > 0.05).all(dim=1, keepdim=True)
        return ambiguity * rivals_supported * torch.zeros_like(score).scatter(1, top, shifts) / self.scale



Module2 = LocalRivalPrototypes
