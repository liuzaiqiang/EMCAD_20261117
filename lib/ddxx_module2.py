"""研究候选：双向成对支撑纠偏。全分辨率 logit 细化，不改变标签、损失或评价。"""
import torch
from torch import nn
import torch.nn.functional as F

class Module2(nn.Module):
    """输入 z=[B,K,H,W], native=[B,K,H/4,W/4], image=[B,1/3,H,W]。"""
    def __init__(self, classes, gain=0.1, window=3, eps=0.05, temperature=0.5):
        super().__init__()
        self.classes=classes
        self.gain,self.window,self.eps,self.temperature=gain,window,eps,temperature
        self.amount=nn.Parameter(torch.zeros(1,classes,1,1))


    def pool(self,x):
        return F.avg_pool2d(x,self.window,stride=1,padding=self.window//2,count_include_pad=False)

    def forward(self,z,native,image):
        if z.ndim!=4 or native.ndim!=4 or image.ndim!=4 or z.shape[1]!=self.classes or native.shape[1]!=self.classes:
            raise ValueError("Module2: expected BCHW logits and image")
        if z.shape[0]!=image.shape[0] or native.shape[0]!=z.shape[0] or image.shape[-2:]!=z.shape[-2:] or tuple(4*d for d in native.shape[-2:])!=z.shape[-2:]:
            raise ValueError("Module2: incompatible native/output/image grid")
        if image.shape[1] not in (1,3):
            raise ValueError("Module2: expected grayscale or RGB image")
        # 在 FP32 计算局部统计，避免 AMP 下除法不稳定。
        v=z.float()
        n=native.float()
        i=image.float()
        i=(i-i.mean((2,3),keepdim=True))/(i.var((2,3),unbiased=False,keepdim=True)+self.eps).sqrt()
        g=i.mean(1,keepdim=True)
        # 水平/垂直成对邻居；仅在两侧对该像素有一致修正倾向时回写。
        vp=F.pad(v,(1,1,1,1),mode="replicate")
        gp=F.pad(g,(1,1,1,1),mode="replicate")
        pairs=[(vp[:,:,1:-1,:-2],vp[:,:,1:-1,2:],gp[:,:,1:-1,:-2],gp[:,:,1:-1,2:]),
               (vp[:,:,:-2,1:-1],vp[:,:,2:,1:-1],gp[:,:,:-2,1:-1],gp[:,:,2:,1:-1])]
        accum=0
        for l,r,gl,gr in pairs:
            a,b=l-v,r-v
            support=torch.sigmoid(a*b/self.temperature)
            affinity=torch.exp(-((gl-g).abs()+(gr-g).abs())/self.temperature)
            accum=accum+support*affinity*(a+b)/2
        delta=accum/2
        # 保留原始 logit 主路；多类残差去公共偏移。
        if self.classes>1:
            delta=delta-delta.mean(1,keepdim=True)
        correction=self.gain*torch.sigmoid(self.amount)*torch.tanh(delta)
        return z+correction.to(z.dtype)
