"""Supervise mixed coarse cells according to subcell variation and point coverage."""
import torch
import torch.nn.functional as F


def distribution(target, channels):
    labels = target[:, 0] if target.ndim == 4 else target
    if channels == 1:
        return labels[:, None].float()
    return F.one_hot(labels.long(), channels).permute(0, 3, 1, 2).float()


@torch.no_grad()
def cell_targets(y, size, selected):
    children = F.adaptive_avg_pool2d(y, (2 * size[0], 2 * size[1]))
    parent = F.avg_pool2d(children, 2)
    # For binary labels the omitted background contributes the same absolute difference.
    variation = (children - F.interpolate(parent, scale_factor=2, mode="nearest")).abs().sum(1, keepdim=True)
    if y.size(1) > 1:
        variation = variation * 0.5
    uncovered = 1 if selected is None else 1 - F.adaptive_avg_pool2d(selected, size)
    weights = 1 + F.avg_pool2d(variation, 2) * uncovered
    return parent, weights / weights.mean((2, 3), keepdim=True)


def coarse_loss(heads, target, indices=None):
    y = distribution(target, heads[0].size(1))
    selected = None
    if indices is not None:
        selected = torch.zeros_like(y[:, :1], memory_format=torch.contiguous_format)
        selected.flatten(1).scatter_(1, indices, 1.0)
    losses = []
    for z in heads:
        labels, weights = cell_targets(y, z.shape[-2:], selected)
        if z.size(1) == 1:
            ce = F.binary_cross_entropy_with_logits(z.float(), labels, reduction="none")
        else:
            ce = -(labels * z.float().log_softmax(1)).sum(1, keepdim=True)
        losses.append((ce * weights).mean())
    return torch.stack(losses).mean()
