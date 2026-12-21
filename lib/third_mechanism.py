"""CGAO: 共享编码器梯度冲突感知监督. Training-only dense supervision."""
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
    """Estimate auxiliary-vs-final conflict on a shared encoder parameter."""
    def __init__(self,strength):
        self.strength=strength
        self.probe=None

    @staticmethod
    def conflict(a,b):
        # b is the final objective gradient. Only opposing directions matter.
        a,b=a.detach().float().flatten(),b.detach().float().flatten()
        na,nb=a.norm(),b.norm()
        cos=(a*b).sum()/(na*nb+1e-12)
        risk=(-cos).clamp(0,1)*(na/(nb+1e-12)).clamp(0,1)
        return torch.where(torch.isfinite(risk),risk,torch.zeros_like(risk))

    def augment(self,total,outputs,mode,model,final_loss,amp_scale=1.):
        k=len(groups_for(mode,len(outputs)))
        if k<=1:
            return total
        if self.probe is None:
            raw=model.module if hasattr(model,"module") else model
            self.probe=next((p for p in reversed(list(raw.backbone.parameters()))
                             if p.requires_grad and p.ndim>=2),None)
            if self.probe is None:
                raise RuntimeError("CGAO requires a trainable encoder weight")
        final=final_loss()
        aux=(total-final)/(k-1)
        scale=min(float(amp_scale),1024.)
        a=torch.autograd.grad(aux*scale,self.probe,retain_graph=True,allow_unused=True)[0]
        b=torch.autograd.grad(final*scale,self.probe,retain_graph=True,allow_unused=True)[0]
        if a is None or b is None:
            return total
        risk=self.conflict(a/scale,b/scale)
        # Transfer only a bounded fraction of the auxiliary budget, no gradient surgery.
        transfer=self.strength*risk
        return (1-transfer)*total+transfer*k*final
