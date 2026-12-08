"""坐标差异定位 + 方位对比校正; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_zbdw_fwdc"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.row=nn.Conv2d(self.h,self.h,1)
        self.col=nn.Conv2d(self.h,self.h,1)
    def mix(self,u,v):
        d=v-u
        r=self.row(d.mean(3,keepdim=True)).tanh()
        c=self.col(d.mean(2,keepdim=True)).tanh()
        return .5*(r+c)*u
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.select=nn.Conv2d(2*self.h,2,1)
    def mix(self,u,v):
        a=v.mean(3,keepdim=True)-u.mean(3,keepdim=True)
        b=v.mean(2,keepdim=True)-u.mean(2,keepdim=True)
        w=self.select(torch.cat((u,v),1)).softmax(1)
        return w[:,0:1]*(a-mean(a))+w[:,1:2]*(b-mean(b))
