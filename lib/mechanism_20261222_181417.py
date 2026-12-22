"""Training-only SPAR. See SPAR_20261222_181417.md for attribution and ablation details."""
import os

import torch

NAME = "SPAR"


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


def scale_backward(x, gain):
    """Identity in the forward pass, detached positive diagonal gain in backward."""
    fixed = x.detach()
    return fixed + (x - fixed) * gain.to(x.dtype)


def prediction_and_labels(logits, labels):
    truth = labels.reshape_as(logits[:, 0])
    if logits.size(1) == 1:
        return (logits[:, 0] > 0).long(), (truth >= 0.5).long()
    return logits.argmax(1), truth.long()


def route(outputs, labels, amount):
    """Find wrong predictions outside the per-class support on one or two axes."""
    z = outputs[-1]
    with torch.no_grad():
        pred, truth = prediction_and_labels(z, labels)
        risk = torch.zeros_like(pred, dtype=torch.float32)
        for c in range(1, max(2, z.size(1))):
            gt = truth == c
            mask = pred == c
            # Missing spans (recall) and excess spans (precision) are symmetric.
            for axis in (1, 2):
                missing = gt & ~mask.any(dim=axis, keepdim=True)
                excess = mask & ~gt.any(dim=axis, keepdim=True)
                risk += 0.5 * (missing | excess).float()
        risk.clamp_(max=1)
        # Normalize within each image, including empty masks.
        gain = 1 + amount * risk
        gain = gain / gain.mean((1, 2), keepdim=True)
    return outputs[:-1] + [scale_backward(z, gain.unsqueeze(1))]
