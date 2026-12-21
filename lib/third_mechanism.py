"""GTPC: 标签引导的强度扰动一致性. Training-only dense supervision."""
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
    """Ground-truth-gated, deterministic intensity-perturbation consistency."""
    def __init__(self,strength):
        self.strength=strength

    @staticmethod
    def teacher(model,images,epoch):
        # Existing normalization is preserved. No new RNG draws or running-stat updates.
        center=images.mean((2,3),keepdim=True)
        view=center+(images-center)*(1.1 if epoch%2==0 else .9)
        modes=[(m,m.training) for m in model.modules()]
        try:
            model.eval()
            with torch.no_grad():
                return model(view,mode="test")[-1].float()
        finally:
            for m,training in modes:
                m.training=training

    @staticmethod
    def consistency(student,teacher,target):
        p,y=prob_target(student,target)
        q,_=prob_target(teacher.detach(),target)
        with torch.no_grad():
            # Image-level trust based on dense Brier improvement, no selected pixels.
            e=(p.detach()-y).square().sum(1).mean((1,2))
            eq=(q-y).square().sum(1).mean((1,2))
            gate=((e-eq)/(e+.01)).clamp(0,1)
        kl=(q*(q.clamp_min(1e-7).log()-p.clamp_min(1e-7).log())).sum(1).mean((1,2))
        return (gate*kl.clamp_min(0)).mean()

    def augment(self,total,outputs,target,mode,model,images,epoch,max_epochs):
        progress=epoch/max(1,max_epochs-1)
        if progress<.1:
            return total
        teacher=self.teacher(model,images,epoch)
        return total+self.strength*len(groups_for(mode,len(outputs)))*self.consistency(outputs[-1],teacher,target)
