"""软形态填充 + 区域连通扩散; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_rxtc_qylt"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.select=nn.Conv2d(2*self.h,self.h,1)
    def mix(self,u,v):
        dilated=F.max_pool2d(u,3,1,1)
        closed=-F.max_pool2d(-dilated,3,1,1)
        return self.select(torch.cat((u,v),1)).sigmoid()*(closed-u)
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.conduct=nn.Conv2d(2*self.h,1,1)
        self.diff=depth(self.h,3)
    def mix(self,u,v):
        mask=self.conduct(torch.cat((u,local_range(v)),1)).sigmoid()
        e=energy(v-pool(v))
        return mask/(1+e)*self.diff(pool(u,5)-u)
