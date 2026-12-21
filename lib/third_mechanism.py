"""TADS: 双时间尺度学习轨迹驱动组合监督. Training-only dense supervision."""
import itertools
import torch
import torch.nn.functional as F


def prob_target(z, target):
    """Return dense float32 class probabilities and matching targets."""
    target = target[:, 0] if target.ndim == 4 else target
    if z.size(1) == 1:
        p = z.float().sigmoid()
        y = target[:, None].float()
        return torch.cat((1-p, p), 1), torch.cat((1-y, y), 1)
    p = z.float().softmax(1)
    y = F.one_hot(target.long(), z.size(1)).permute(0, 3, 1, 2).float()
    return p, y


def groups_for(mode, n):
    if mode == "mutation":
        return [g for m in range(1,n+1) for g in itertools.combinations(range(n), m)]
    if mode == "paper":
        return [(i,) for i in range(n)] + [tuple(range(n))]
    if mode == "deep_supervision":
        return [(i,) for i in range(n)]
    if mode == "last_layer":
        return [(n-1,)]
    raise ValueError("Unknown supervision " + mode)


class Mechanism:
    """Two-timescale learning trajectory and residual-error balance."""
    def __init__(self, strength):
        self.strength = strength
        self.fast = self.slow = None

    @torch.no_grad()
    def weights(self, outputs, target, groups):
        errors = []
        for z in outputs:
            p, y = prob_target(z, target)
            mass = y.sum((0,2,3))
            present = mass > 0
            # class-conditional multiclass Brier, macro-average present classes
            pixel = (p-y).square().sum(1,keepdim=True)
            e = ((pixel*y).sum((0,2,3))/mass.clamp_min(1))
            errors.append((e*present).sum()/present.sum().clamp_min(1))
        e = torch.stack(errors).clamp_min(1e-4)
        if not torch.isfinite(e).all():
            return e.new_ones(len(groups))
        first = self.fast is None
        if first:
            self.fast = self.slow = e.clone()
            return e.new_ones(len(groups))
        self.fast = .8*self.fast + .2*e
        self.slow = .98*self.slow + .02*e
        # slow progress alone is ambiguous: also consider absolute residual difficulty
        score = (self.fast/self.slow.clamp_min(1e-4)).log().clamp(-1,1)
        score += .5*(self.fast/self.fast.mean().clamp_min(1e-4)).log().clamp(-1,1)
        raw = torch.stack([score[list(g)].mean() for g in groups])
        # Keep the inference head's singleton loss exactly at one.
        other = torch.tensor([tuple(g)!=(len(outputs)-1,) for g in groups],device=e.device)
        w = torch.ones_like(raw)
        w[other] = 1+self.strength*(raw[other].softmax(0)*other.sum()-1)
        return w

    def supervised(self, outputs, target, mode, loss_fn):
        groups = groups_for(mode,len(outputs))
        weights = self.weights(outputs,target,groups)
        return sum(w*loss_fn(sum(outputs[i] for i in g)) for w,g in zip(weights,groups))
