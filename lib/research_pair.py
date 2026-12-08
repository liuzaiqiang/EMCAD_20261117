"""边界语义门控 + 异向轮廓补偿; independent research hypothesis, not an official paper reproduction."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_bjyg_yzlb"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.horiz=depth(self.h,(1,3))
        self.vert=depth(self.h,(3,1))
        self.weight=nn.Conv2d(2*self.h,2,1)
    def mix(self,u,v):
        w=self.weight(torch.cat((u,v),1)).softmax(1)
        return w[:,0:1]*self.horiz(u-pool(u,(1,3)))+w[:,1:2]*self.vert(u-pool(u,(3,1)))
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.edge=depth(self.h,3)
        self.mask=nn.Conv2d(2*self.h,1,1)
    def mix(self,u,v):
        e=local_range(v)
        m=self.mask(torch.cat((e,(u-v).abs()),1)).sigmoid()
        return m*self.edge(v-pool(v))+ (1-m)*(pool(u)-u)
