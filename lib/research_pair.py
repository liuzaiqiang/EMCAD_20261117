"""稀少响应提取 + 漏检证据补偿; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_xsxy_ljbc"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.score=nn.Conv2d(self.h,1,1)
        self.gate=nn.Conv2d(2*self.h,self.h,1)
    def mix(self,u,v):
        w=(self.score(v).float().flatten(2)/.5).softmax(-1)
        rare=(u.float().flatten(2)*w).sum(-1).unsqueeze(-1).unsqueeze(-1).to(u.dtype)
        return self.gate(torch.cat((mean(u),rare),1)).sigmoid()*(rare-mean(u))*u
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.occupy=nn.Conv2d(self.h,1,1)
        self.detail=depth(self.h,3)
    def mix(self,u,v):
        d=v-pool(v,5)
        score=energy(d)/(energy(v)+energy(pool(v,5))+1e-3)
        return (1-self.occupy(u).sigmoid())*score.clamp(0,1)*self.detail(v-u)
