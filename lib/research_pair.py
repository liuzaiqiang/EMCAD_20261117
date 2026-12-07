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

PAIR_NAME="261208_pwyz_yxxs"

class SkipRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(2*h,5,1)
    def forward(self,g,s):
        x,context=s,g
        u=self.local(x)
        v=self.context(context)
        # 五点核的两个相反方向必须共同支持一条局部连接，而非单侧决定。
        logits=self.w(torch.cat([u,v],1)).float()
        adj=neighbors(logits)
        opp=(0,2,1,4,3)
        # 采用解码流余弦相似度抑制跨边界混合，中心位置允许保真。
        vf=v.float()
        context_neighbors=neighbors(vf)
        scores=[]
        for i,j in enumerate(opp):
            mutual=0.5*(logits[:,i:i+1]+adj[i][:,j:j+1])
            affinity=F.cosine_similarity(vf,context_neighbors[i],dim=1,eps=1e-6).unsqueeze(1) if i else torch.ones_like(mutual)
            scores.append(mutual+affinity)
        w=torch.cat(scores,1).softmax(1).to(u.dtype)
        z=sum(w[:,i:i+1]*(p-u) for i,p in enumerate(neighbors(u)))
        return x+self.scale.tanh()*self.out(z)

class DecoderRefiner(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,h,1,bias=False)
        self.context=nn.Conv2d(c,h,1,bias=False)
        self.out=nn.Conv2d(h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(0.1))
        self.w=nn.Conv2d(h,4,1)
    def forward(self,g,s):
        x,context=g,s
        u=self.local(x)
        v=self.context(context)
        w=self.w(v).sigmoid()
        z=sum(w[:,i:i+1]*torch.exp(-(p-v).abs())*(q-u) for i,(p,q) in enumerate(zip(neighbors(v)[1:],neighbors(u)[1:])))/4
        return x+self.scale.tanh()*self.out(z)
