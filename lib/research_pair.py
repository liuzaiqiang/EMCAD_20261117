"""通道条件滤波 + 空间可信校正; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_tdtl_kjkx"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.filter=nn.Conv1d(2,1,3,padding=1,bias=False)
    def mix(self,u,v):
        a=u.mean((2,3))
        b=(v-pool(v,3)).abs().mean((2,3))
        w=self.filter(torch.stack((a,b),1)).sigmoid().transpose(1,2).unsqueeze(-1)
        return (2*w-1)*u
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.reliability=nn.Conv2d(2*self.h,1,1)
    def mix(self,u,v):
        a,b=u-pool(u),v-pool(v)
        trust=self.reliability(torch.cat((a,b),1)).sigmoid()*((similarity(a,b)+1)*.5)
        return (1-trust)*(pool(u,5)-u)+trust*b
