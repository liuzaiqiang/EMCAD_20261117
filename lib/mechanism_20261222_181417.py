"""Training-only BPCS. See BPCS_20261222_181417.md for attribution and ablation details."""
import os

import torch
from torch.nn import functional as F

NAME = "BPCS"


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


def point_loss(logits, target, indices, labels, amount):
    """Couple selected endpoints of annotated interfaces through detached errors."""
    if logits.size(1) == 1:
        errors = F.binary_cross_entropy_with_logits(logits[:, 0], target.float(), reduction="none")
    else:
        errors = F.cross_entropy(logits, target.long(), reduction="none")
    with torch.no_grad():
        # Sentinel index n denotes a missing point. Padding must never bridge rows.
        batch, height, width = labels.shape
        n = indices.size(1)
        slots = indices.new_full((batch, height * width), n)
        slots.scatter_(1, indices, torch.arange(n, device=indices.device).expand_as(indices))
        padded = F.pad(slots.view(batch, height, width), (1, 1, 1, 1), value=n).flatten(1)
        center = indices + 2 * torch.div(indices, width, rounding_mode="floor") + width + 3
        risk = F.pad(1 - torch.exp(-errors), (0, 1))
        classes = F.pad(target, (0, 1))
        paired = torch.zeros_like(errors)
        for offset in (-1, 1, -width - 2, width + 2):
            neighbor = padded.gather(1, center + offset)
            opposite = (neighbor != n) & (classes.gather(1, neighbor) != target)
            paired = torch.maximum(paired, opposite * risk.gather(1, neighbor))
        # A difficult opposite endpoint lends weight to its partner, without a new target.
        weight = 1 + amount * paired
        weight = weight / weight.mean(1, keepdim=True)
    return (errors * weight).mean()
