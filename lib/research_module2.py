"""Boundary correction on the final segmentation head's native 1/4 grid."""
import torch
from torch import nn
import torch.nn.functional as F


class CycleSupportedBonds(nn.Module):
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
        # 直连除了外观相近，还需要有一条穿过相邻网格方格的替代路径。
        directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
        weights = {}
        for offset in directions:
            peer, valid = _neighbor(embedding, *offset)
            weights[offset] = valid * torch.exp(-(peer - embedding).square().mean(1, keepdim=True) / self.scale)
        result = torch.zeros_like(score)
        total = torch.zeros_like(score[:, :1])
        for axis in directions:
            row, col = axis
            via = []
            for side in ((col, row), (-col, -row)):
                across, _ = _neighbor(weights[axis], *side)
                last, _ = _neighbor(weights[side], *axis)
                via.append(weights[side] * across * last)
            supported = weights[axis] * torch.maximum(via[0], via[1])
            peer_score, _ = _neighbor(score, *axis)
            result = result + supported * (peer_score - score)
            total = total + supported
        return result / (1 + total)


def _neighbor(value, row, col):
    # 环绕位只用于张量平移，valid 将跨图像边缘的边排除出算子。
    height, width = value.shape[-2:]
    rows = torch.arange(height, device=value.device) + row
    cols = torch.arange(width, device=value.device) + col
    valid = ((rows >= 0) & (rows < height))[:, None] & ((cols >= 0) & (cols < width))[None, :]
    return torch.roll(value, shifts=(-row, -col), dims=(-2, -1)), valid


Module2 = CycleSupportedBonds
