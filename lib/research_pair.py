"""语义通道对齐 + 交互差异回写; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_ytdd_jjhr"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.key=nn.Conv2d(self.h,self.h,1,bias=False)
    def mix(self,u,v):
        q=F.normalize(u.float().flatten(2),dim=-1,eps=1e-4)
        k=F.normalize(self.key(v).float().flatten(2),dim=-1,eps=1e-4)
        w=torch.bmm(q,k.transpose(1,2)).softmax(-1)
        return torch.bmm(w,v.float().flatten(2)).reshape_as(u).to(u.dtype)-u
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.supply=nn.Conv2d(2*self.h,self.h,1)
        self.reject=nn.Conv2d(2*self.h,self.h,1)
    def mix(self,u,v):
        a=self.supply(torch.cat((u,v),1)).sigmoid()
        b=self.reject(torch.cat((u,(u-v).abs()),1)).sigmoid()
        return a*v-b*u
