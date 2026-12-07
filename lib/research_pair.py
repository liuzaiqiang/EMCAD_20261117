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
        # 两条特征流使用同一竞争分配，但分别聚合原型；不将弱一致性区域强制拉向跳连原型。
        a=self.w(torch.cat([u,v],1)).flatten(2).float().softmax(1)
        mass=a.sum(-1).unsqueeze(1).clamp_min(1e-6)
        pu=torch.bmm(u.flatten(2).float(),a.transpose(1,2)).float()/mass
        pv=torch.bmm(v.flatten(2).float(),a.transpose(1,2)).float()/mass
        agreement=(1+F.cosine_similarity(pu,pv,dim=1,eps=1e-6))*0.5
        reliability=torch.bmm(agreement.unsqueeze(1),a).reshape(u.shape[0],1,*u.shape[2:])
        # 均匀分配表示聚类边界不确定；确定性为零时保持当前解码特征。
        certainty=((a.max(1).values-0.25)/0.75).reshape(u.shape[0],1,*u.shape[2:])
        target=torch.bmm(pv,a).reshape_as(u)
        z=(reliability*certainty*(target-u.float())).to(u.dtype)
        return x+self.scale.tanh()*self.out(z)
