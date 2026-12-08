"""边界偏移校正 + 困难像素细炼; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_bjpz_knxl"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.offset=nn.Conv2d(2*self.h,2,3,padding=1)
        self.edge=nn.Conv2d(self.h,1,1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
    def mix(self,u,v):
        d=u-pool(u)
        flow=self.offset(torch.cat((d,v),1)).tanh()
        return self.edge(d).sigmoid()*(affine_sample(u,flow)-u)
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.hard=nn.Conv2d(2*self.h,1,1)
        self.refine=nn.Sequential(depth(self.h,3),nn.GELU(),nn.Conv2d(self.h,self.h,1))
    def mix(self,u,v):
        d=v-u
        w=self.hard(torch.cat((d.abs(),local_range(v)),1)).sigmoid()
        return w*self.refine(d)
