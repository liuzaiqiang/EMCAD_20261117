"""CPU smoke tests for all eight flag combinations, binary and multiclass."""
import os,sys,hashlib
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from lib.networks import EMCADNet
from lib.research_261129 import capture_training_flags,train_forward,add_auxiliary_loss
from lib.third_config import capture_third_flags
NAME="CBCR"
torch.set_num_threads(1)

def check(k,d,p,m):
    os.environ.update(DYSAMPLE_ENABLED=str(d),POINTREND_ENABLED=str(p),
                      MECHANISM_ENABLED=str(m))
    if m:
        os.environ.pop("MECHANISM_STRENGTH",None)
    else:
        os.environ["MECHANISM_STRENGTH"]="invalid-and-ignored"
    args=SimpleNamespace(supervision="deep_supervision")
    capture_training_flags(args)
    capture_third_flags(args)
    torch.manual_seed(182)
    net=EMCADNet(num_classes=k,pretrain=False,research_flags=args.research_flags)
    x=torch.randn(2,1,64,64)
    out,aux=train_forward(net,x)
    target=torch.randint(max(k,2),(2,64,64))
    if k==1: target=target[:,None].float()
    def loss_fn(z):
        return F.binary_cross_entropy_with_logits(z.float(),target) if k==1 else F.cross_entropy(z.float(),target)
    loss=sum(loss_fn(z) for z in out)
    if m:
        from lib.third_mechanism import Mechanism
        third=Mechanism(args.mechanism_strength)
        if NAME=="TADS":
            weights=third.weights(out,target,[(0,),(1,),(2,),(3,)])
            assert torch.all(weights==1)
            loss=third.supervised(out,target,args.supervision,loss_fn)
        elif NAME=="CGAO":
            loss=third.augment(loss,out,args.supervision,net,lambda: loss_fn(out[-1]))
        elif NAME=="GTPC":
            loss=third.augment(loss,out,target,args.supervision,net,x,3,5)
            assert net.training and all(mod.training for mod in net.modules())
        else:
            loss=third.augment(loss,out,target,args.supervision)
    else:
        assert "lib.third_mechanism" not in sys.modules
    loss=add_auxiliary_loss(loss,aux,target)
    assert torch.isfinite(loss)
    loss.backward()
    grads=[q.grad for q in net.parameters() if q.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    net.eval()
    with torch.no_grad():
        pred=net(x)[-1]
        assert pred.shape==(2,k,64,64)
    if not m:
        h=hashlib.sha256()
        for t in [*out,loss,pred,torch.get_rng_state(),*grads]:
            h.update(t.detach().numpy().tobytes())
        print("HASH",k,d,p,h.hexdigest(),flush=True)
    print("PASS",NAME,k,d,p,m,flush=True)

if __name__=="__main__":
    # All off checks before module import in the enabled checks.
    for m in (0,1):
        for k in (1,9):
            for d,p in ((0,0),(0,1),(1,0),(1,1)):
                check(k,d,p,m)
