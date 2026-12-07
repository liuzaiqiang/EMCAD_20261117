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

PAIR_NAME="261208_kxgyc_cdxx"

class SkipRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.k1=nn.Conv2d(h,h,3,padding=1,groups=h)
        self.k2=nn.Conv2d(h,h,3,padding=2,dilation=2,groups=h)
        self.k3=nn.Conv2d(h,h,3,padding=3,dilation=3,groups=h)
        self.w=nn.Conv2d(2*h,3,1)
    def forward(self,g,s):
        x,context=s,g
        u=self.local(x)
        v=self.context(context)
        w=self.w(torch.cat([u,v],1)).softmax(1)
        z=w[:,0:1]*self.k1(u)+w[:,1:2]*self.k2(u)+w[:,2:3]*self.k3(u)-u
        return x+self.scale.tanh()*self.out(z)

class DecoderRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(2*h,2,1)
    def forward(self,g,s):
        x,context=g,s
        u=self.local(x)
        v=self.context(context)
        small,large=lp(v,3),lp(v,7)
        w=self.w(torch.cat([u,v],1)).softmax(1)
        z=w[:,0:1]*(small-u)+w[:,1:2]*(large-u)
        return x+self.scale.tanh()*self.out(z)
