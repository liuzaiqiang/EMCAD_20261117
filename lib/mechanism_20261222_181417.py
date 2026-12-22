"""Training-only PGPS. See PGPS_20261222_181417.md for attribution and ablation details."""
import os

import torch

NAME = "PGPS"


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
def pair_scores(score, probability, prior, count, amount):
    """Balance ordered class competitions inside the uncertain shortlist."""
    classes = probability.size(1)
    leaders = probability.topk(2, dim=1).indices.flatten(2)
    switch = leaders[:, 0] != prior.argmax(dim=1).flatten(1)
    # In binary tasks this still separates the two directions and cross-head flips.
    keys = 2 * (classes * leaders[:, 0] + leaders[:, 1]) + switch.long()
    best, candidates = score.topk(min(score.size(1), 3 * count), dim=1)
    keys = keys.gather(1, candidates)
    counts = score.new_zeros(score.size(0), 2 * classes * classes)
    counts.scatter_add_(1, keys, torch.ones_like(best))
    support = counts.gather(1, keys)
    # Singletons get little uplift. The most frequent stratum gets none.
    rarity = 1 - (support / counts.amax(1, keepdim=True)).sqrt()
    bonus = rarity * (support / (support + 4))
    return score.scatter(1, candidates, best * (1 + amount * bonus))
