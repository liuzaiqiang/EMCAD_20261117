"""Allocate supervision only when the final prediction improves on the auxiliary heads."""
import torch


@torch.no_grad()
def gain_gate(outputs, target, indices=None):
    """Detached per-image balance of gains and regressions on shared coordinates."""
    y = (target[:, 0] if target.ndim == 4 else target).flatten(1)
    if indices is not None:
        y = y.gather(1, indices)

    def brier(z):
        z = z.flatten(2)
        if indices is not None:
            z = z.gather(2, indices[:, None].expand(-1, z.size(1), -1))
        if z.size(1) == 1:
            return 2 * (z[:, 0].float().sigmoid() - y.float()).square()
        p = z.float().softmax(1)
        return (1 + p.square().sum(1) - 2 * p.gather(1, y.long()[:, None])[:, 0]).clamp_min(0)

    delta = sum(brier(z) for z in outputs[:-1]) / (len(outputs) - 1) - brier(outputs[-1])
    return (delta.mean(1).relu() / (delta.abs().mean(1) + 0.01)).mean()


def blend(total, final, mode, outputs, target, indices, progress, strength):
    count = len(outputs)
    groups = {"mutation": 2**count - 1, "paper": count + 1,
              "deep_supervision": count}[mode]
    ratio = strength * progress * gain_gate(outputs, target, indices)
    return (1 - ratio) * total + ratio * groups * final
