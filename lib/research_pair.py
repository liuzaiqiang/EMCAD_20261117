"""空间采样对齐 + 内容重组校正; independent research hypothesis, not an official paper reproduction."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_kjsy_nrcz"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.offset=nn.Conv2d(3*self.h,2,3,padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
    def mix(self,u,v):
        offset=self.offset(torch.cat((u,v,u-v),1)).tanh()
        return affine_sample(u,offset)-u
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.k3=depth(self.h,3)
        self.k5=depth(self.h,5)
        self.weight=nn.Conv2d(2*self.h,3,1)
    def mix(self,u,v):
        w=self.weight(torch.cat((u,v),1)).softmax(1)
        return w[:,1:2]*(self.k3(u)-u)+w[:,2:3]*(self.k5(u)-u)
