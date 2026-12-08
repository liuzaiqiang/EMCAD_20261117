"""Shared numerical primitives for MIS candidates; no trainable shared singleton."""
import torch
import torch.nn as nn
import torch.nn.functional as F

def pool(x,k=3):
    p=k//2 if isinstance(k,int) else tuple(t//2 for t in k)
    return F.avg_pool2d(x,k,1,p,count_include_pad=False)

def mean(x):
    return x.mean((2,3),keepdim=True)

def energy(x):
    return x.float().abs().mean(1,keepdim=True).to(x.dtype)

def normalize(x):
    y=x.float()
    return ((y-y.mean((2,3),keepdim=True))*torch.rsqrt(y.var((2,3),unbiased=False,keepdim=True)+1e-4)).to(x.dtype)

def similarity(x,y):
    return F.cosine_similarity(x.float(),y.float(),dim=1,eps=1e-4).unsqueeze(1).to(x.dtype)

def resize(x,ref):
    return F.interpolate(x,size=ref.shape[-2:],mode="bilinear",align_corners=False)

def depth(h,k=3,d=1):
    p=(k//2)*d if isinstance(k,int) else tuple((i//2)*d for i in k)
    return nn.Conv2d(h,h,k,padding=p,dilation=d,groups=h,bias=False)

def local_range(x):
    return F.max_pool2d(x,3,1,1)+F.max_pool2d(-x,3,1,1)

def affine_sample(x,offset):
    # offsets are in pixels on the current feature grid; bounded, align_corners=False
    n,c,h,w=x.shape
    yy=(torch.arange(h,device=x.device,dtype=torch.float32)+.5)*2/h-1
    xx=(torch.arange(w,device=x.device,dtype=torch.float32)+.5)*2/w-1
    grid=torch.stack((xx[None,:].expand(h,w),yy[:,None].expand(h,w)),-1)[None].expand(n,-1,-1,-1)
    delta=offset.float().permute(0,2,3,1)*offset.new_tensor([2/w,2/h]).float()
    return F.grid_sample(x.float(),grid+delta,mode="bilinear",padding_mode="border",align_corners=False).to(x.dtype)

class Refiner(nn.Module):
    """Each instance owns its own weights. A targets skip; B targets decoder."""
    def __init__(self,c,role):
        super().__init__()
        from lib.research_control import module_options
        self.role=role
        self.gain=module_options(role)["RESEARCH_"+role+"_GAIN"]
        self.h=max(8,min(c//4,32))
        self.local=nn.Conv2d(c,self.h,1,bias=False)
        self.context=nn.Conv2d(c,self.h,1,bias=False)
        self.out=nn.Conv2d(self.h,c,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(.1))
    def forward(self,g,s):
        x,y=(s,g) if self.role=="A" else (g,s)
        u,v=self.local(x),self.context(y)
        z=self.mix(u,v)
        return x+self.gain*self.scale.tanh()*self.out(z.to(u.dtype))

def prototypes(u,v,weights):
    # query-dependent pooled tokens, linear in HW for fixed token count
    n,c,h,w=u.shape
    a=weights.float().flatten(2).softmax(-1)
    p=torch.bmm(a,v.float().flatten(2).transpose(1,2))
    q=F.normalize(u.float().flatten(2).transpose(1,2),dim=-1,eps=1e-4)
    k=F.normalize(p,dim=-1,eps=1e-4)
    wgt=torch.bmm(q,k.transpose(1,2)).softmax(-1)
    return torch.bmm(wgt,p).transpose(1,2).reshape(n,c,h,w).to(u.dtype)
