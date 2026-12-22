"""Training-only CITE. See CITE_20261222_181417.md for attribution and ablation details."""
import os

import torch
from torch.nn import functional as F

NAME = "CITE"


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
    """Prioritize persistent interior mistakes that survive two spatial scales."""
    if len(outputs) < 2:
        return outputs
    z = outputs[-1]
    with torch.no_grad():
        pred, truth = prediction_and_labels(z, labels)
        prior, _ = prediction_and_labels(outputs[-2], labels)
        persistent = ((pred != truth) & (prior == pred)).unsqueeze(1).float()
        target = truth.unsqueeze(1).float()
        risk = torch.zeros_like(target)
        for radius in (2, 5):
            size = 2 * radius + 1
            high = F.max_pool2d(target, size, 1, radius)
            low = -F.max_pool2d(-target, size, 1, radius)
            # Only homogeneous reference neighborhoods qualify. Isolated slips get less weight.
            density = F.avg_pool2d(persistent, size, 1, radius, count_include_pad=False)
            risk += 0.5 * (high == low) * density.sqrt()
        gain = 1 + amount * persistent * risk
        gain = gain / gain.mean((2, 3), keepdim=True)
    return outputs[:-1] + [scale_backward(z, gain)]
