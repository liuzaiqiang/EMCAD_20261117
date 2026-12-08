"""区域低秩检索 + 轴向互证; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_qdjs_zxhz"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.key=nn.Conv2d(self.h,self.h,1,bias=False)
    def mix(self,u,v):
        n,c,h,w=u.shape
        small=F.adaptive_avg_pool2d(v,(min(h,4),min(w,4)))
        q=F.normalize(u.float().flatten(2).transpose(1,2),dim=-1,eps=1e-4)
        k=F.normalize(self.key(small).float().flatten(2),dim=1,eps=1e-4)
        a=torch.bmm(q,k).softmax(-1)
        z=torch.bmm(a,small.float().flatten(2).transpose(1,2))
        return z.transpose(1,2).reshape_as(u).to(u.dtype)-u
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.weight=nn.Conv2d(2*self.h,2,1)
    def mix(self,u,v):
        r=v.mean(3,keepdim=True).expand_as(v)
        c=v.mean(2,keepdim=True).expand_as(v)
        w=self.weight(torch.cat((u,v),1)).softmax(1)
        return w[:,0:1]*similarity(u,r)*(r-u)+w[:,1:2]*similarity(u,c)*(c-u)
