"""以可检验的局部统计量替代 LGAG 联合投影和标量空间门。"""
import torch
from torch import nn
from torch.nn import functional as F


class SkipEvidence(nn.Module):
    """g 和 x 均为 [B,C,H,W]，返回与解码主路相加的跳连贡献。"""

    def __init__(self, channels: int, mode: str, temperature: float, window: int, epsilon: float = 0.01):
        super().__init__()
        self.channels = channels
        self.mode = mode
        self.temperature = temperature
        self.window = window
        self.epsilon = epsilon
        self.read_decoder = nn.Conv2d(channels, channels, 1, groups=channels)
        self.read_skip = nn.Conv2d(channels, channels, 1, groups=channels)
        self.calibrate = nn.Conv2d(channels, channels, 1, groups=channels)
        for layer in (self.read_decoder, self.read_skip, self.calibrate):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _mean(self, tensor: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(tensor, self.window, stride=1, padding=self.window // 2,
                            count_include_pad=False)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape != g.shape or x.shape[1] != self.channels:
            raise ValueError("SkipEvidence requires equal BCHW tensors at the same decoder level")
        # 在 FP32 中计算二阶统计量，避免混合精度下方差抵消和乘积溢出。
        a, b = self.read_decoder(g).float(), self.read_skip(x).float()
        a_low, b_low = self._mean(a), self._mean(b)
        a_high, b_high = a - a_low, b - b_low
        contribution = x
        if self.mode == "signagree":
            score = a_high * b_high / (self.epsilon + a_high.abs() * b_high.abs())
        elif self.mode == "predictres":
            # 去除 decoder 局部趋势已经可解释的 skip 分量。
            score = -self._mean((a_low - b_low).abs())
            contribution = x - self._mean(x)
        elif self.mode == "stdreject":
            # 标准化创新量：相同残差在平坦区比纹理区更值得抑制。
            residual = b - a
            scale = (self._mean(a_high.square() + b_high.square()) + self.epsilon).sqrt()
            score = 1 - residual.abs() / scale
        elif self.mode == "crosscoherence":
            # 用协方差量化邻域结构共现，排除仅均值一致的纹理。
            energy = (self._mean(a_high.square()) * self._mean(b_high.square()) + self.epsilon).sqrt()
            score = self._mean(a_high * b_high) / energy
        else:
            raise ValueError("Unknown skip evidence mode: " + self.mode)
        score = self.calibrate(score.to(x.dtype))
        gate = (score.float() / self.temperature).sigmoid().to(x.dtype)
        return contribution * gate
