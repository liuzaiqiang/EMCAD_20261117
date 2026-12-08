"""多原型语义提取 + 原型竞争辨别; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_dyyt_yjdb"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.map=nn.Conv2d(self.h,3,1)
    def mix(self,u,v):
        return prototypes(u,u,self.map(v))-u
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.assign=nn.Conv2d(self.h,4,1)
        self.conf=nn.Conv2d(2*self.h,self.h,1)
    def mix(self,u,v):
        w=self.assign(v)
        p=prototypes(u,v,w)
        n=prototypes(u,v,-w)
        return self.conf(torch.cat((u,p-n),1)).sigmoid()*(p-n)
