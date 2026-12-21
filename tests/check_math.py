"""Targeted deterministic checks for the mechanism, separate from network smoke."""
import torch,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.third_mechanism import Mechanism,groups_for
torch.set_num_threads(1)
name="TADS"
m=Mechanism(.2)
if name=="TADS":
    y=torch.ones(2,2,2,dtype=torch.long)
    out=[torch.full((2,1,2,2),-2.) for i in range(4)]
    for mode,k in [("mutation",15),("paper",5),("deep_supervision",4)]:
        m=Mechanism(.25); groups=groups_for(mode,4)
        assert (m.weights(out,y,groups)==1).all()
        out2=[out[0]+8,out[1]+4,out[2],out[3]]
        w=m.weights(out2,y,groups)
        assert torch.isfinite(w).all() and (w>0).all()
        torch.testing.assert_close(w.sum(),torch.tensor(float(k)))
        assert w[groups.index((3,))]==1 and not torch.allclose(w,torch.ones_like(w))
elif name=="CEDS":
    y=torch.tensor([[[[1.,0.]]]])
    z=torch.tensor([[[[-4.,-4.]]]],requires_grad=True)
    loss=m.penalty(z,y)
    assert m.history[0,0]>m.history[1,0]
    loss.backward(); assert z.grad[0,0,0,0]<0 and z.grad[0,0,0,1]>0
    for y in [torch.zeros_like(y),torch.ones_like(y)]:
        assert torch.isfinite(m.penalty(z,y))
    assert not m.history.requires_grad
elif name=="CBCR":
    # Opposite image-level biases in same probability bin cancel in the pooled term.
    y=torch.tensor([[[[0.]]],[[[1.]]]])
    z=torch.zeros_like(y,requires_grad=True)
    loss=m.penalty(z,y)
    torch.testing.assert_close(loss,torch.tensor(.125))
    loss.backward()
    assert z.grad[0].item()>0 and z.grad[1].item()<0
elif name=="CGAO":
    a=torch.tensor([1.,0.]); b=torch.tensor([-1.,0.])
    assert m.conflict(a,b)>.99
    assert m.conflict(a,a)==0 and m.conflict(a,torch.tensor([0.,1.]))==0
    torch.testing.assert_close(m.conflict(.5*a,b),torch.tensor(.5))
    assert m.conflict(torch.zeros_like(a),b)==0
elif name=="GTPC":
    y=torch.ones(2,1,2,2)
    z=torch.zeros_like(y,requires_grad=True)
    better=torch.full_like(y,3.); worse=-better
    assert m.consistency(z,worse,y)==0
    loss=m.consistency(z,better,y)
    assert loss>0
    loss.backward();assert (z.grad<0).all()
print("math PASS",name)
