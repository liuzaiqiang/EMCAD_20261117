"""CBCR: 图像内与批次联合类别置信度校准. Training-only dense supervision."""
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
    """Two-level, classwise soft-bin calibration with fixed membership gradients."""
    def __init__(self,strength):
        self.strength=strength

    def penalty(self,logits,target):
        p,y=prob_target(logits,target)
        if logits.size(1)==1:
            p,y=p[:,1:],y[:,1:]
        bins=5
        residual=p-y
        # Detached triangular confidence memberships partition [0,1].
        local=global_=p.new_zeros(())
        for i in range(bins):
            w=(1-(p.detach()*(bins-1)-i).abs()).clamp_min(0)
            mass=w.sum((2,3))
            signed=(w*residual).sum((2,3))
            local=local+(signed.square()/mass.clamp_min(1e-6)).mean()
            global_=global_+(signed.sum(0).square()/mass.sum(0).clamp_min(1e-6)).mean()
        # Within-image squared calibration gaps limit cancellation across cases.
        # The pooled gap separately optimizes calibration of the batch distribution.
        pixels=p.shape[-2]*p.shape[-1]
        return .5*(local/pixels+global_/(p.shape[0]*pixels))

    def augment(self,total,outputs,target,mode):
        return total+self.strength*len(groups_for(mode,len(outputs)))*self.penalty(outputs[-1],target)
