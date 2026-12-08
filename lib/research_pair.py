"""方差保真降噪 + 邻域稳健聚合; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_fcbz_lxjd"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.select=nn.Conv2d(2*self.h,self.h,1)
    def mix(self,u,v):
        x,y=u.float(),v.float()
        mx,my=pool(x,3),pool(y,3)
        vx=(pool(x*x,3)-mx*mx).clamp_min(0)
        vy=(pool(y*y,3)-my*my).clamp_min(0)
        shrink=(vx-vy).clamp_min(0)/(vx+vy+1e-3)
        return self.select(torch.cat((u,v),1)).sigmoid()*shrink.to(u.dtype)*(mx.to(u.dtype)-u)
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.logits=nn.Conv2d(2*self.h,4,1)
    def mix(self,u,v):
        p=F.pad(u,(1,1,1,1),mode="replicate")
        q=F.pad(v,(1,1,1,1),mode="replicate")
        h,w=u.shape[-2:]
        offs=((0,1),(2,1),(1,0),(1,2))
        vals=[p[:,:,i:i+h,j:j+w] for i,j in offs]
        costs=[energy(a-u)+energy(q[:,:,i:i+h,j:j+w]-v) for a,(i,j) in zip(vals,offs)]
        wt=(self.logits(torch.cat((u,v),1))-torch.cat(costs,1)).softmax(1)
        return sum(wt[:,i:i+1]*(a-u) for i,a in enumerate(vals))
