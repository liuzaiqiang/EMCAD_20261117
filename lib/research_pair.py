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

PAIR_NAME="261208_qyyd_jzjz"

class SkipRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(h,4,1)
    def forward(self,g,s):
        x,context=s,g
        u=self.local(x)
        v=self.context(context)
        a=self.w(v).flatten(2).softmax(-1)
        proto=torch.bmm(u.flatten(2),a.transpose(1,2))
        score=torch.bmm(F.normalize(proto,dim=1).transpose(1,2),F.normalize(u.flatten(2),dim=1))
        z=torch.bmm(proto,score.softmax(1)).reshape_as(u)-u
        return x+self.scale.tanh()*self.out(z)

class DecoderRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(2*h,4,1)
    def forward(self,g,s):
        x,context=g,s
        u=self.local(x)
        v=self.context(context)
        a=self.w(torch.cat([u,v],1)).flatten(2).softmax(1)
        proto=torch.bmm(v.flatten(2),a.transpose(1,2))/(a.sum(-1).unsqueeze(1)+1e-6)
        z=torch.bmm(proto,a).reshape_as(u)-u
        return x+self.scale.tanh()*self.out(z)
