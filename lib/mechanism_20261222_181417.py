"""Training-only RSTG. See RSTG_20261222_181417.md for attribution and ablation details."""
import os

import torch

NAME = "RSTG"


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


def protect_reference(other, current, amount):
    """Guard the adjacent head against feedback from a less decisive prediction."""
    def winner_and_margin(z):
        if z.size(1) == 1:
            p = z[:, 0].float().sigmoid()
            return p > 0.5, (2 * p - 1).abs()
        top = z.float().softmax(1).topk(2, dim=1)
        return top.indices[:, 0], top.values[:, 0] - top.values[:, 1]

    with torch.no_grad():
        reference, ref_margin = winner_and_margin(other)
        prediction, margin = winner_and_margin(current)
        risk = (reference != prediction) * (ref_margin - margin).clamp_min(0)
        gain = 1 - amount * risk.unsqueeze(1)
    fixed = other.detach()
    return fixed + (other - fixed) * gain.to(other.dtype)
