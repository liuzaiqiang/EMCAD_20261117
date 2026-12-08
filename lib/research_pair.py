"""HD95-oriented research candidate 2; feature refinement, not metric modification."""
import torch
import torch.nn as nn
import torch.nn.functional as F

PAIR_NAME = "261208_cdxzz_cytp_fix2"
# 默认值、最小值、最大值；全部可通过启动命令的同名环境变量覆盖。
SETTINGS = {
    "A": {"RESEARCH_A_GAIN": (0.65,0.0,1.0), "RESEARCH_A_TEMP": (0.25,0.05,2.0), "RESEARCH_A_FLOOR": (0.20,0.0,1.0)},
    "B": {"RESEARCH_B_GAIN": (0.7,0.0,1.0), "RESEARCH_B_TEMP": (0.25,0.05,2.0), "RESEARCH_B_FLOOR": (0.20,0.0,1.0)},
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
        super().__init__(c,"A",4)
    def forward(self,g,s):
        u,v = self.local(s),self.context(g)
        # 水平、垂直和二维邻域是独立候选，允许沿边界方向而不是跨边界平滑。
        pools = (lp(u,(1,5)),lp(u,(5,1)),lp(u,3))
        contexts = (lp(v,(1,5)),lp(v,(5,1)),lp(v,3))
        penalties = [torch.maximum(relative_difference(u,p),relative_difference(v,q)) for p,q in zip(pools,contexts)]
        penalty = torch.cat([torch.zeros_like(penalties[0])] + penalties,1)
        logits = self.w(torch.cat([u,v],1)).float()
        w = (logits-penalty/self.temp).softmax(1).to(u.dtype)
        z = sum(w[:,i+1:i+2]*(p-u) for i,p in enumerate(pools))
        # floor 在方向约束之外保留小幅原始可学习残差。
        raw = logits.softmax(1).to(u.dtype)
        z0 = sum(raw[:,i+1:i+2]*(p-u) for i,p in enumerate(pools))
        return self.finish(s,(1-self.floor)*z+self.floor*z0)

class DecoderRefiner(_Refiner):
    def __init__(self,c):
        super().__init__(c,"B",0)
    def forward(self,g,s):
        u,v = self.local(g),self.context(s)
        diff = v-u
        d3,d5 = lp(diff,3),lp(diff,5)
        # 用两种邻域共同支持的上下文方向，对不可靠的逐点差异做软融合。
        coarse = (d3+d5)*0.5
        trust = gate(agreement(diff,coarse),self.temp,self.floor).to(diff.dtype)
        learned = self.w(torch.cat([u,v,diff.abs()],1)).sigmoid()
        return self.finish(g,learned*(trust*diff+(1-trust)*coarse))
