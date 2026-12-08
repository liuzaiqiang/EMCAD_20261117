"""通道去冗余 + 竞争式互补融合; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_tdqy_jzhr"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.strength=nn.Conv2d(2*self.h,self.h,1)
    def mix(self,u,v):
        n,c,h,w=u.shape
        z=u.float().flatten(2)
        z=F.normalize(z-z.mean(-1,keepdim=True),dim=-1,eps=1e-4)
        corr=torch.bmm(z,z.transpose(1,2)).abs()
        mask=1-torch.eye(c,device=u.device,dtype=corr.dtype)[None]
        redundancy=(corr*mask).mean(-1).view(n,c,1,1).to(u.dtype)
        m=self.strength(torch.cat((mean(u),mean(v)),1)).sigmoid()
        return -m*redundancy*u
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.choose=nn.Conv2d(3*self.h,2*self.h,1)
    def mix(self,u,v):
        n,c,h,w=u.shape
        p=self.choose(torch.cat((u,v,(u-v).abs()),1)).view(n,2,c,h,w).softmax(1)
        return p[:,0]*u+p[:,1]*v-u
