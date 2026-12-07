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

PAIR_NAME="261208_zzqx_jbxt"

class SkipRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(3*h,2*h,1)
    def forward(self,g,s):
        x,context=s,g
        u=self.local(x)
        v=self.context(context)
        # 先用跨流局部结构相似度对轴向聚合加权，减弱背景的长程污染。
        weight=(1+F.cosine_similarity((u-lp(u,3)).float(),(v-lp(v,3)).float(),dim=1,eps=1e-6)).unsqueeze(1)*0.5
        weight=weight+0.1
        row=((v.float()*weight).sum(3,keepdim=True)/weight.sum(3,keepdim=True)).to(u.dtype).expand_as(u)
        col=((v.float()*weight).sum(2,keepdim=True)/weight.sum(2,keepdim=True)).to(u.dtype).expand_as(u)
        # 两个方向独立生成门控，局部 skip 提供当前位置条件。
        a,b=self.w(torch.cat([u,row,col],1)).tanh().chunk(2,1)
        z=u*(a+b)*0.5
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
        local=v-lp(v,3)
        z=self.w(torch.cat([u,local],1)).tanh()*torch.sigmoid(u)
        return x+self.scale.tanh()*self.out(z)
