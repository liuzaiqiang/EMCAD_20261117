"""统计调谐 + 纹理语义分解; independent research hypothesis."""
from lib.mis_common import *
PAIR_NAME="261208_MIS_tjtx_wlfj"
SETTINGS={"A":{"RESEARCH_A_GAIN":(0.65,0.0,1.0)},"B":{"RESEARCH_B_GAIN":(0.65,0.0,1.0)}}

class SkipRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"A")
        self.mod=nn.Conv2d(2*self.h,self.h,1)
    def mix(self,u,v):
        a,b=u.float(),v.float()
        am,bm=mean(a),mean(b)
        av,bv=a.var((2,3),unbiased=False,keepdim=True),b.var((2,3),unbiased=False,keepdim=True)
        ratio=torch.sqrt((bv+1e-3)/(av+1e-3)).clamp(.5,2.)
        aligned=((a-am)*ratio+bm).to(u.dtype)
        return self.mod(torch.cat((mean(u),mean(v)),1)).sigmoid()*(aligned-u)
class DecoderRefiner(Refiner):
    def __init__(self,c):
        super().__init__(c,"B")
        self.weight=nn.Conv2d(2*self.h,self.h,1)
    def mix(self,u,v):
        lo=pool(u,5)
        a,b=u-lo,v-pool(v,5)
        w=self.weight(torch.cat((mean(a.abs()),mean(b.abs())),1)).sigmoid()
        return w*(pool(v,5)-lo)+(1-w)*(normalize(a)-a)
