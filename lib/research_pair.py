"""轴向连贯增强 + 条带支撑重建; independent research hypothesis, not an official paper reproduction."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_zxly_tdzl"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.row=depth(self.h,(1,7))
        self.col=depth(self.h,(7,1))
        self.pick=nn.Conv2d(2*self.h,2,1)
    def mix(self,u,v):
        w=self.pick(torch.cat((u,v),1)).softmax(1)
        return w[:,0:1]*self.row(u)+w[:,1:2]*self.col(u)
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.pick=nn.Conv2d(self.h,2,1)
    def mix(self,u,v):
        w=self.pick(u).softmax(1)
        r=v.mean(3,keepdim=True)
        c=v.mean(2,keepdim=True)
        return w[:,0:1]*(r-pool(u,3))+w[:,1:2]*(c-pool(u,3))
