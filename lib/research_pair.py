"""HD95-oriented research candidate 1; feature refinement, not metric modification."""
import torch
import torch.nn as nn
import torch.nn.functional as F

PAIR_NAME = "261208_cdxzz_cytp_fix1"
# 默认值、最小值、最大值；全部可通过启动命令的同名环境变量覆盖。
SETTINGS = {
    "A": {"RESEARCH_A_GAIN": (0.65,0.0,1.0), "RESEARCH_A_TEMP": (0.25,0.05,2.0), "RESEARCH_A_FLOOR": (0.20,0.0,1.0), "RESEARCH_A_EDGE_THRESHOLD": (0.40,0.0,1.0)},
    "B": {"RESEARCH_B_GAIN": (0.65,0.0,1.0), "RESEARCH_B_TEMP": (0.25,0.05,2.0), "RESEARCH_B_FLOOR": (0.20,0.0,1.0)},
}

def lp(x, k=3):
    # 对奇数尺寸和小特征图保持空间尺寸；边界不把补零计入平均值。
    pad = k // 2 if isinstance(k, int) else tuple(v // 2 for v in k)
    return F.avg_pool2d(x, k, stride=1, padding=pad, count_include_pad=False)

def relative_difference(x, y):
    # 先转 FP32，避免低精度下的除零；逐位置归一化差异范围为 [0,1]。
    a, b = x.float(), y.float()
    value = (a-b).abs().mean(1, keepdim=True) / ((a.abs()+b.abs()).mean(1, keepdim=True)+1e-4)
    return value.clamp(0,1)

def agreement(x, y):
    # 在压缩通道中计算余弦一致性；零向量用 eps 防止 NaN。
    return F.cosine_similarity(x.float(), y.float(), dim=1, eps=1e-4).unsqueeze(1).clamp(-1,1)

def gate(score, temp, floor):
    return floor + (1.0-floor)*torch.sigmoid(score/temp)

class _Refiner(nn.Module):
    def __init__(self, c, module, branches):
        super().__init__()
        from lib.research_control import module_options
        opts = module_options(module)
        prefix = "RESEARCH_" + module + "_"
        self.gain = opts[prefix+"GAIN"]
        self.temp = opts[prefix+"TEMP"]
        self.floor = opts[prefix+"FLOOR"]
        self.options = opts
        h = max(8,min(c//4,32))
        self.local = nn.Conv2d(c,h,1,bias=False)
        self.context = nn.Conv2d(c,h,1,bias=False)
        self.out = nn.Conv2d(h,c,1,bias=False)
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.w = nn.Conv2d(2*h,branches,1) if module == "A" else nn.Conv2d(3*h,h,1)

    def finish(self, x, z):
        # 外层残差系数有界，不改变输入输出形状；不对原特征原地赋值。
        return x + self.gain*self.scale.tanh()*self.out(z.to(dtype=x.dtype))

class SkipRefiner(_Refiner):
    def __init__(self,c):
        super().__init__(c,"A",3)
    def forward(self,g,s):
        u,v = self.local(s),self.context(g)
        u3,u5 = lp(u,3),lp(u,5)
        w = self.w(torch.cat([u,v],1)).softmax(1)
        # 强边缘处抑制平滑残差；解码语义和跳连任一路含高频信息都可保护。
        edge = torch.maximum(relative_difference(u,u3), relative_difference(v,lp(v,3)))
        keep = gate(self.options["RESEARCH_A_EDGE_THRESHOLD"]-edge,self.temp,self.floor).to(u.dtype)
        z = w[:,1:2]*(u3-u) + w[:,2:3]*(u5-u)
        return self.finish(s,keep*z)

class DecoderRefiner(_Refiner):
    def __init__(self,c):
        super().__init__(c,"B",0)
    def forward(self,g,s):
        u,v = self.local(g),self.context(s)
        r = self.w(torch.cat([u,v,(u-v).abs()],1)).sigmoid()*(v-u)
        r3 = lp(r,3)
        # 邻域方向相符的修正保留更多，孤立且不一致的修正得到抑制。
        support = gate(agreement(r,r3),self.temp,self.floor).to(r.dtype)
        z = support*r + (1-support)*r3
        return self.finish(g,z)
