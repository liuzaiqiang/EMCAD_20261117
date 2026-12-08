"""区域上下文聚集 + 多尺度场景校正; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_qykj_dccj"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.mixw=nn.Conv2d(2*self.h,3,1)
    def mix(self,u,v):
        w=self.mixw(torch.cat((u,v),1)).softmax(1)
        out=0
        for i,k in enumerate((1,2,4)):
            p=F.adaptive_avg_pool2d(v,(min(k,v.shape[-2]),min(k,v.shape[-1])))
            out=out+w[:,i:i+1]*(resize(p,u)-u)
        return out
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.near=depth(self.h,3,1)
        self.far=depth(self.h,3,4)
        self.merge=nn.Conv2d(3*self.h,self.h,1)
    def mix(self,u,v):
        return self.merge(torch.cat((self.near(u),self.far(u),v-u),1))
