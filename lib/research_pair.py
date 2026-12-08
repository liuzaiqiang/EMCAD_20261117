"""小目标空洞聚合 + 反向遗漏挖掘; independent research hypothesis, not an official paper reproduction."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_xmbkj_fxyj"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.ops=nn.ModuleList([depth(self.h,3,d) for d in (1,2,3)])
        self.weight=nn.Conv2d(2*self.h,3,1)
    def mix(self,u,v):
        w=self.weight(torch.cat((u,v),1)).softmax(1)
        return sum(w[:,i:i+1]*op(u) for i,op in enumerate(self.ops))
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.occupancy=nn.Conv2d(self.h,1,1)
        self.evidence=nn.Conv2d(self.h,1,1)
    def mix(self,u,v):
        reverse=1-self.occupancy(u).sigmoid()
        evidence=self.evidence(v-pool(v,5)).sigmoid()
        return reverse*evidence*(v-u)
