"""Training-only OAGC. See OAGC_20261222_181417.md for attribution and ablation details."""
import os

import torch

NAME = "OAGC"


def strength():
    enabled = os.environ.get("MECHANISM_ENABLED", "0")
    if enabled == "0":
        return 0.0
    if enabled != "1":
        raise ValueError("MECHANISM_ENABLED must be 0 or 1")
    value = float(os.environ.get("MECHANISM_STRENGTH", "0.2"))
    if not 0.0 < value <= 1.0:
        raise ValueError("MECHANISM_STRENGTH must be in (0, 1]")
    return value


def route_offsets(response, detail, mix, contrast, amount):
    """Limit noisy detail updates when the two proposals cancel in weak contrast."""
    with torch.no_grad():
        a = (1 - mix.float()) * response.float()
        b = mix.float() * detail.float()
        total = a.abs() + b.abs()
        opposition = (total - (a + b).abs()).clamp_min(0) / (total + 1e-4)
        gain = 1 - amount * opposition * (1 - contrast.float())
    fixed = detail.detach()
    return fixed + (detail - fixed) * gain.to(detail.dtype)
