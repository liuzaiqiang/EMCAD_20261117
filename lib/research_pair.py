"""拉普拉斯层次细化 + 轮廓方向协证; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_lpcx_lkxz"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.pick=nn.Conv2d(2*self.h,2,1)
    def mix(self,u,v):
        a,b=pool(u,3),pool(u,7)
        w=self.pick(torch.cat((v,v-pool(v,3)),1)).softmax(1)
        return w[:,0:1]*(u-a)+w[:,1:2]*(a-b)
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.x=depth(self.h,(1,3))
        self.y=depth(self.h,(3,1))
        self.mixw=nn.Conv2d(2*self.h,2,1)
    def mix(self,u,v):
        ux,uy=u-pool(u,(1,3)),u-pool(u,(3,1))
        vx,vy=v-pool(v,(1,3)),v-pool(v,(3,1))
        w=self.mixw(torch.cat((u,v),1)).softmax(1)
        return w[:,0:1]*((similarity(ux,vx)+1)*.5)*self.x(vx-ux)+w[:,1:2]*((similarity(uy,vy)+1)*.5)*self.y(vy-uy)
