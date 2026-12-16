"""研究候选：子像素均值守恒细节。全分辨率 logit 细化，不改变标签、损失或评价。"""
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
        self.phase = nn.Conv2d(2, classes, 1, bias=False)
        nn.init.normal_(self.phase.weight,std=0.01)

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
        # 原图高频相位与预测梯度联合生成 4x4 子像素残差，
        # 在每个原生格内去掉均值，避免新增类别证据的整体漂移。
        detail=g-F.interpolate(F.avg_pool2d(g,4,4),scale_factor=4,mode="nearest")
        edge=v-self.pool(v)
        cue=torch.cat((detail,edge.abs().mean(1,keepdim=True)),1)
        raw=self.phase(cue.to(self.phase.weight.dtype)).float()
        delta=raw-F.interpolate(F.avg_pool2d(raw,4,4),scale_factor=4,mode="nearest")
        # 保留原始 logit 主路；多类残差去公共偏移。
        if self.classes>1:
            delta=delta-delta.mean(1,keepdim=True)
        correction=self.gain*torch.sigmoid(self.amount)*torch.tanh(delta)
        correction=correction-F.interpolate(F.avg_pool2d(correction,4,4),scale_factor=4,mode="nearest")
        return z+correction.to(z.dtype)
