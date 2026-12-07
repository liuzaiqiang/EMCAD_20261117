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

PAIR_NAME="261208_xfxy_jbgf"

class SkipRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(2*h,h,1)
    def forward(self,g,s):
        x,context=s,g
        u=self.local(x)
        v=self.context(context)
        score=u-u.mean((2,3),keepdim=True)
        z=F.relu(score)*self.w(torch.cat([score,v],1)).sigmoid()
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
        w=self.w(torch.cat([u,v],1)).softmax(1)
        z=w[:,0:1]*(F.max_pool2d(v,3,1,1)-lp(v,3))+w[:,1:2]*(F.max_pool2d(v,5,1,2)-lp(v,5))
        return x+self.scale.tanh()*self.out(z)
