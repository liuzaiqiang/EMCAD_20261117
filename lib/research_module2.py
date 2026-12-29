"""Boundary correction on the final segmentation head's native 1/4 grid."""
import torch
from torch import nn
import torch.nn.functional as F


class AppearanceRoutedSaddles(nn.Module):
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
        # 2×2 对角符号交错时，用对角与轴向外观匹配差决定是否拆除该像素的鞍点。
        value = torch.tanh(score / self.scale)
        result = torch.zeros_like(score)
        for row, col in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            vertical, _ = _neighbor(value, row, 0)
            horizontal, _ = _neighbor(value, 0, col)
            diagonal, valid = _neighbor(value, row, col)
            saddle = (value * diagonal).relu() * (-value * vertical).relu() * (-value * horizontal).relu()
            e_v, _ = _neighbor(embedding, row, 0)
            e_h, _ = _neighbor(embedding, 0, col)
            e_d, _ = _neighbor(embedding, row, col)
            along = ((embedding - e_v).square() + (embedding - e_h).square()).mean(1, keepdim=True) / 2
            across = (embedding - e_d).square().mean(1, keepdim=True)
            prefer_axes = ((across - along) / self.scale).tanh().relu()
            result = result + valid * saddle * prefer_axes * ((vertical + horizontal) / 2 - value)
        return result / 4


def _neighbor(value, row, col):
    # 环绕位只用于张量平移，valid 将跨图像边缘的边排除出算子。
    height, width = value.shape[-2:]
    rows = torch.arange(height, device=value.device) + row
    cols = torch.arange(width, device=value.device) + col
    valid = ((rows >= 0) & (rows < height))[:, None] & ((cols >= 0) & (cols < width))[None, :]
    return torch.roll(value, shifts=(-row, -col), dims=(-2, -1)), valid


Module2 = AppearanceRoutedSaddles
