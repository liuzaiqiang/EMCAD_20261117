"""Training-only APDS. See APDS_20261222_181417.md for attribution and ablation details."""
import os

import torch

NAME = "APDS"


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


def route(outputs, labels, amount):
    """Conserve the sum of coarse-head multipliers at each pixel."""
    if len(outputs) < 3:
        return outputs
    with torch.no_grad():
        target = labels.reshape_as(outputs[0][:, 0])

        def true_score(z):
            if z.size(1) == 1:
                p = z[:, 0].float().sigmoid()
                return target * p + (1 - target) * (1 - p)
            return z.float().softmax(1).gather(1, target.long().unsqueeze(1)).squeeze(1)

        coarse = torch.stack([true_score(z) for z in outputs[:-1]])
        final = true_score(outputs[-1])
        # Redistribute only where the deployed head still needs evidence.
        centered = coarse - coarse.mean(0, keepdim=True)
        gains = 1 + amount * centered * (1 - final)
    auxiliaries = [scale_backward(z, gain.unsqueeze(1)) for z, gain in zip(outputs[:-1], gains)]
    return auxiliaries + [outputs[-1]]
