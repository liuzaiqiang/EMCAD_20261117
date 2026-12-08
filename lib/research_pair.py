"""尺度像素选择 + 面积感知调谐; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_chxz_mjgt"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.choose=nn.Conv2d(2*self.h,3,1)
    def mix(self,u,v):
        w=self.choose(torch.cat((u,v),1)).softmax(1)
        return sum(w[:,i:i+1]*(u-pool(u,k)) for i,k in enumerate((3,5,7)))
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.occupancy=nn.Conv2d(self.h,1,1)
        self.choose=nn.Conv2d(self.h+1,self.h,1)
        self.small=depth(self.h,3)
        self.large=depth(self.h,5,2)
    def mix(self,u,v):
        p=mean(self.occupancy(u).sigmoid())
        w=self.choose(torch.cat((mean(v),p),1)).sigmoid()
        return w*self.small(u)+(1-w)*self.large(u)
