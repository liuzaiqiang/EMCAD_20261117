"""CEDS: 类别条件误差方向监督. Training-only dense supervision."""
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
    """Directional class-conditional error learning with a detached history."""
    def __init__(self, strength):
        self.strength = strength
        self.history = self.seen = None

    def penalty(self, logits, target):
        p,y = prob_target(logits,target)
        if logits.size(1)==1:
            p,y=p[:,1:],y[:,1:]  # one binary foreground task, no duplicate background
        dims=(0,2,3)
        pos,neg=y.sum(dims),(1-y).sum(dims)
        # Conditional squared misses and false alarms, normalized separately.
        errs=torch.stack((((1-p).square()*y).sum(dims)/pos.clamp_min(1),
                          (p.square()*(1-y)).sum(dims)/neg.clamp_min(1)),dim=0)
        valid=torch.stack((pos>0,neg>0))
        with torch.no_grad():
            if self.history is None:
                self.history=torch.zeros_like(errs)
                self.seen=torch.zeros_like(valid)
            h=torch.where(self.seen,.9*self.history+.1*errs.detach(),errs.detach())
            self.history=torch.where(valid & torch.isfinite(h),h,self.history)
            self.seen=self.seen|valid
            # A class's historical miss-vs-false-alarm asymmetry sets direction.
            delta=(self.history[0]-self.history[1])/(self.history.sum(0)+.01)
            delta=torch.where(self.seen.all(0),delta,0.)
            w=torch.stack((1+.5*delta,1-.5*delta))
            w=w*valid
            w=w/w.sum(0,keepdim=True).clamp_min(1e-6)
        return (errs*w).sum(0).mean()

    def augment(self,total,outputs,target,mode):
        return total+self.strength*len(groups_for(mode,len(outputs)))*self.penalty(outputs[-1],target)
