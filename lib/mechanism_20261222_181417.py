"""Training-only TQPS. See TQPS_20261222_181417.md for attribution and ablation details."""
import os

import torch
from torch.nn import functional as F

NAME = "TQPS"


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
def select(score, height, width, count, amount):
    """Reserve up to amount of the hard quota for distinct high-risk tiles."""
    grid = score.reshape(-1, 1, height, width)
    peaks, positions = F.max_pool2d(grid, 8, stride=8, ceil_mode=True, return_indices=True)
    quota = min(max(1, round(count * amount)), peaks[0].numel())
    # A tile with only easy points cannot displace a point outside the top 2K pool.
    shortlist = score.topk(min(2 * count, score.size(1)), dim=1).indices
    eligible = torch.zeros_like(score, dtype=torch.bool).scatter_(1, shortlist, True)
    winners = peaks.flatten(1).topk(quota, dim=1).indices
    reserved = positions.flatten(1).gather(1, winners)
    priority = torch.zeros_like(eligible).scatter_(1, reserved, True) & eligible
    return score.masked_fill(priority, torch.inf).topk(count, dim=1).indices
