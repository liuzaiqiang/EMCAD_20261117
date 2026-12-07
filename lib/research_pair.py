"""EMCAD 成对研究候选，不是引用论文的官方复现。"""
import torch
import torch.nn as nn
import torch.nn.functional as F
def lp(x,k=3):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def norm(x):
    m=lp(x)
    return (x-m)*torch.rsqrt((lp(x*x)-m*m).clamp_min(0)+1e-4)
def neighbors(x):
    p=F.pad(x,(1,1,1,1),mode="replicate")
    return [x,p[:,:,1:-1,:-2],p[:,:,1:-1,2:],p[:,:,:-2,1:-1],p[:,:,2:,1:-1]]

PAIR_NAME="261208_tjdy_jbhy"

class SkipRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(4*h,2*h,1)
    def forward(self,g,s):
        x,context=s,g
        u=self.local(x)
        v=self.context(context)
        # 两条流的统计量以 FP32 计算，避免半精度方差消减误差。
        uf,vf=u.float(),v.float()
        mu=uf.mean((2,3),keepdim=True)
        mv=vf.mean((2,3),keepdim=True)
        sd=(uf.var((2,3),unbiased=False,keepdim=True)+1e-4).sqrt()
        sv=(vf.var((2,3),unbiased=False,keepdim=True)+1e-4).sqrt()
        a,b=self.w(torch.cat([mu,sd,mv,sv],1).to(u.dtype)).tanh().chunk(2,1)
        # 全局与局部标准化并行，按两条流局部对比度的几何平均决定混合比例。
        lu,lv=lp(uf,3),lp(vf,3)
        su=(lp((uf-lu).square(),3)+1e-4).sqrt()
        sl=(lp((vf-lv).square(),3)+1e-4).sqrt()
        r=((su/(su+sd))*(sl/(sl+sv))).sqrt()
        local=(uf-lu)/su
        global_feature=(uf-mu)/sd
        z=(a.float()*((1-r)*global_feature+r*local)+b.float()).to(u.dtype)
        return x+self.scale.tanh()*self.out(z)

class DecoderRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(2*h,h,1)
    def forward(self,g,s):
        x,context=g,s
        u=self.local(x)
        v=self.context(context)
        z=self.w(torch.cat([norm(u),norm(v)],1)).sigmoid()*(norm(v)-norm(u))
        return x+self.scale.tanh()*self.out(z)
