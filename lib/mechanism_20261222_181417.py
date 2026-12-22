"""Training-only RCRS. See RCRS_20261222_181417.md for attribution and ablation details."""
import os

import torch
from torch.nn import functional as F

NAME = "RCRS"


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


@torch.no_grad()
def revisit_scores(score, previous, probability, prior, amount):
    """Discount already visited parent cells only if both heads now agree."""
    batch, _, height, width = probability.shape
    visited = score.new_zeros(batch, (height // 2) * (width // 2))
    visited.scatter_(1, previous, 1.0)
    parent = visited.view(batch, 1, height // 2, width // 2)
    covered = F.interpolate(parent, scale_factor=2, mode="nearest").flatten(1)
    top = probability.topk(2, dim=1)
    margin = top.values[:, 0] - top.values[:, 1]
    agree = top.indices[:, 0] == prior.argmax(dim=1)
    discount = covered * (margin * agree).flatten(1)
    return score * (1 - amount * discount)
