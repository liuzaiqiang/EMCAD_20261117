"""研究候选：光度保边通量细化。全分辨率 logit 细化，不改变标签、损失或评价。"""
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
        # 对相邻位置计算对称边通量，净流入修正 logit；边界无外部通量。
        dx=v[:,:,:,1:]-v[:,:,:,:-1]
        dy=v[:,:,1:,:]-v[:,:,:-1,:]
        wx=torch.exp(-(i[:,:,:,1:]-i[:,:,:,:-1]).abs().mean(1,keepdim=True)/self.temperature)
        wy=torch.exp(-(i[:,:,1:,:]-i[:,:,:-1,:]).abs().mean(1,keepdim=True)/self.temperature)
        fx=wx*torch.tanh(dx)
        fy=wy*torch.tanh(dy)
        delta=(F.pad(fx,(0,1,0,0))-F.pad(fx,(1,0,0,0))+F.pad(fy,(0,0,0,1))-F.pad(fy,(0,0,1,0)))/4
        # 保留原始 logit 主路；多类残差去公共偏移。
        if self.classes>1:
            delta=delta-delta.mean(1,keepdim=True)
        correction=self.gain*torch.sigmoid(self.amount)*delta
        return z+correction.to(z.dtype)
