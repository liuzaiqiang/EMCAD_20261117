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

PAIR_NAME="261208_gdpfl_yygb"

class SkipRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(4*h,3*h,1)
    def forward(self,g,s):
        x,context=s,g
        u=self.local(x)
        v=self.context(context)
        # 以两个空间尺度构造可精确重构的粗结构、过渡带与细节带。
        fine=lp(u,3)
        coarse=lp(u,7)
        mid=fine-coarse
        hi=u-fine
        # 两条流细节同向时提供支持，反向时提供抑制依据；门控可学习。
        support=hi.tanh()*(v-lp(v,3)).tanh()
        a,b,d=self.w(torch.cat([coarse,lp(v,7),mid.abs(),support],1)).tanh().chunk(3,1)
        # 有符号残差，而非原先所有频带均被 sigmoid 衰减。
        z=a*coarse+b*mid+d*hi
        return x+self.scale.tanh()*self.out(z)

class DecoderRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(2*h,h,3,padding=1)
    def forward(self,g,s):
        x,context=g,s
        u=self.local(x)
        v=self.context(context)
        hi=v-lp(v,5)
        z=self.w(torch.cat([lp(u,5),hi.abs()],1)).sigmoid()*hi
        return x+self.scale.tanh()*self.out(z)
