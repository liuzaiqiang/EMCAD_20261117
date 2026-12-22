"""Training-only PHAS. See PHAS_20261222_181417.md for attribution and ablation details."""
import os

import torch

NAME = "PHAS"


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
def shift_batch(images, labels, amount):
    """Sample a new stride-four phase per image, keeping the full foreground."""
    batch, channels, height, width = images.shape
    mask = labels.reshape(batch, height, width)
    phase = torch.randint(-2, 2, (2, batch, 1, 1), device=images.device)
    # The half-stride residue can be represented by either sign without drift.
    signs = torch.randint(0, 2, phase.shape, device=images.device)
    dy, dx = torch.where((phase == -2) & (signs == 1), 2, phase)
    # The four residues of each coordinate are equiprobable before the safety veto.
    rows = torch.arange(height, device=images.device).view(1, height, 1)
    cols = torch.arange(width, device=images.device).view(1, 1, width)
    source_y = (rows - dy).clamp(0, height - 1)
    source_x = (cols - dx).clamp(0, width - 1)
    clipped = (rows + dy < 0) | (rows + dy >= height) | (cols + dx < 0) | (cols + dx >= width)
    repeated = ((rows == 0) & (dy > 0)) | ((rows == height - 1) & (dy < 0))
    repeated = repeated | ((cols == 0) & (dx > 0)) | ((cols == width - 1) & (dx < 0))
    unsafe = ((mask != 0) & (clipped | repeated)).flatten(1).any(1)
    apply = (torch.rand(batch, device=images.device) < amount) & ~unsafe
    index = torch.where(apply[:, None, None], source_y * width + source_x, rows * width + cols)
    flat = index.flatten(1)
    pixels = images.flatten(2).gather(2, flat[:, None].expand(-1, channels, -1))
    shifted = mask.flatten(1).gather(1, flat)
    return pixels.reshape_as(images), shifted.reshape_as(labels)
