"""高频低频分治 + 频带动态选择; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_gpdz_pdxz"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.pick=nn.Conv2d(2*self.h+2,2,1)
    def mix(self,u,v):
        lo=pool(u,5)
        hi=u-lo
        w=self.pick(torch.cat((u,v,energy(hi),energy(v-pool(v,5))),1)).softmax(1)
        return w[:,0:1]*hi+w[:,1:2]*(lo-pool(v,5))
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.select=nn.Conv2d(3*self.h,3,1)
    def mix(self,u,v):
        a,b,d=pool(u,3),pool(u,5),pool(u,7)
        bands=(u-a,a-b,b-d)
        w=self.select(torch.cat(bands,1)).softmax(1)
        return sum(w[:,i:i+1]*z for i,z in enumerate(bands))*((similarity(u,v)+1)*.5)
