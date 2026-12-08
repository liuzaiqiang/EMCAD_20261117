"""局部对比增强 + 区域统计校正; independent research hypothesis, not an official paper reproduction."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_jbdz_qytj"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.mask=nn.Conv2d(2*self.h,self.h,1)
    def mix(self,u,v):
        x=u.float()
        m=pool(x,5)
        z=((x-m)*torch.rsqrt((pool(x*x,5)-m*m).clamp_min(0)+1e-3)).clamp(-4,4).to(u.dtype)
        return self.mask(torch.cat((u,v),1)).sigmoid()*z
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.assign=nn.Conv2d(self.h,2,1)
    def mix(self,u,v):
        p=prototypes(u,v,self.assign(u))
        return (p-u)*((similarity(u,p)+1)*.5)
