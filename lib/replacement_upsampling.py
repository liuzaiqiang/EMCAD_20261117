"""低分辨率重建，替换 EUCB 的高分辨率深度卷积。"""
import torch
from torch import nn
from torch.nn import functional as F


class PhaseReconstruction(nn.Module):
    """[B,C,H,W] -> [B,D,2H,2W]，由粗格点重建四个子像素。"""

    def __init__(self, in_channels: int, out_channels: int, mode: str, strength: float, scale_floor: float = 0.01):
        super().__init__()
        if mode not in {"centerphase", "conservblend", "edgeflux", "limitedslope", "cornercross"}:
            raise ValueError("Unknown phase reconstruction mode: " + mode)
        self.in_channels = in_channels
        self.mode = mode
        self.strength = strength
        self.scale_floor = scale_floor
        self.project = nn.Conv2d(in_channels, out_channels, 1)
        if mode in {"centerphase", "conservblend"}:
            self.predict = nn.Conv2d(in_channels, 4, 3, padding=1)
            nn.init.zeros_(self.predict.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError("PhaseReconstruction expects BCHW with configured input channels")
        z = self.project(x)
        if self.mode == "centerphase":
            # 四相位残差去均值，各父像素重建后仍保持其平均值。
            detail = z - F.avg_pool2d(z, 3, stride=1, padding=1, count_include_pad=False)
            weights = self.predict(x).tanh().unsqueeze(1)
            delta = detail.unsqueeze(2) * (weights - weights.mean(2, keepdim=True))
        else:
            p = F.pad(z, (1, 1, 1, 1), mode="replicate")
            left, right = p[:, :, 1:-1, :-2], p[:, :, 1:-1, 2:]
            up, down = p[:, :, :-2, 1:-1], p[:, :, 2:, 1:-1]
            if self.mode == "edgeflux":
                # 双边通量：跨高反差邻接的增量被抑制。
                directions = [v - z for v in (left, right, up, down)]
                scale = z.abs().mean((-1, -2), keepdim=True).clamp_min(self.scale_floor)
                l, r, u, d = [v / (1 + v.abs() / scale) for v in directions]
            elif self.mode == "limitedslope":
                # minmod 在局部极值处关闭斜率，减少过冲。
                def minmod(a, b):
                    return a.sign() * torch.minimum(a.abs(), b.abs()) * (a * b > 0)

                r = minmod(z - left, right - z)
                d = minmod(z - up, down - z)
                l, u = -r, -d
            else:
                l, r, u, d = left - z, right - z, up - z, down - z
            delta = torch.stack((l + u, r + u, l + d, r + d), dim=2) / 4
            if self.mode == "conservblend":
                # 内容依赖的相位权重，投影回零均值的子像素残差空间。
                delta = delta * self.predict(x).sigmoid().unsqueeze(1)
                delta = delta - delta.mean(2, keepdim=True)
            elif self.mode == "cornercross":
                # 用对角邻点补充正交邻点的插值，保留斜向邻域贡献。
                corners = (p[:, :, :-2, :-2], p[:, :, :-2, 2:],
                           p[:, :, 2:, :-2], p[:, :, 2:, 2:])
                diagonal = torch.stack(corners, dim=2) - z.unsqueeze(2)
                delta = (delta + diagonal / 4) / 2
        phases = z.unsqueeze(2) + self.strength * delta
        return F.pixel_shuffle(phases.flatten(1, 2), 2)
