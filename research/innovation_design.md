# 270101_quaddrift_edgeoffset

同一分割错误可来自区域语义和轮廓定位两环。先检验“局部遮挡导致上下文偏向单个方位”，再检验“分割边界偏离局部纹理轮廓”。A 作用于解码之前，B 可单独处理原始 EMCAD 的末级输出。若 11 不优于较好的单模块，需报告负交互，不主张两者协同。依据是 [基线](code_analysis.md) 中的固定融合与上采样路径及 [相关工作](related_work.md) 对区域一致性和边界位移的分析，尚无本项目的误差分布实证。

### 连接与初始化

A 接收 x4，形状为 B×C4×H/32×W/32，输出同形。令 z=P(x4)，回写 x4 + gain·Q(tanh(context(z)))。P 与 Q 为 1×1 投影，Q 无偏置且标准差为 0.01/√width。原 MSCB 对局部多核进行混合，A 在其前读出专门统计量。小幅初始化降低破坏预训练表征的风险。

B 接收 d1 和原生末头 logits，形状分别为 B×C1×H/4×W/4、B×K×H/4×W/4。嵌入 e=tanh(P(d1))，校正系数为 gain·sigmoid(Q(e))，Q 的偏置初始为 −2。将 correction(s,e) 先 tanh 再乘系数并加回原分数，多类在校正前和限幅后分别减类别均值，单类直接使用前景分数。保持原四头损失与 ×4 插值。B 无法恢复原生网格已彻底丢失的信息。


## module1 · QuadDrift（象限漂移估计）

结构假设为局部遮挡导致上下文偏向单个方位。用四个角到当前位置的矩形积分均值估计两条对角线的背景，偏向内部一致的一对。积分图已知。相对整图池化，按对角矩形估计间的差异选择两组背景。 这一差异需与原机制做等预算对照。

- 优先实验采用四象限均权，比较角落病灶漏分。固定其他开关关闭，同病例比较分层误差。
- 风险为视野边缘有效面积不均。初步创新性评为一般，验证难度中等，需独立标注或按真值构建误差分层。计算风险低至中，固定邻域或累积统计随网格点数线性增长。
- 若目标分层未改善、容量匹配对照同样有效或 HD95 恶化，则不保留该机制主张。

以下为投影之后、限幅之前的实际运算。t 为对应 scale，数值稳定项和邻域大小按算子定义固定。

```python
def context(self, z: torch.Tensor) -> torch.Tensor:
    t = self.scale
    # 用四个角到当前位置的矩形积分均值估计两条对角线的背景，偏向内部一致的一对
    h,w = z.shape[-2:]
    area = torch.arange(1,h+1,device=z.device)[:,None]*torch.arange(1,w+1,device=z.device)
    def quadrant(dims):
        return (z.flip(dims).cumsum(2).cumsum(3)/area).flip(dims)
    a,b,c,d = [quadrant(k) for k in ((),(2,3),(2,),(3,))]
    wgt = (((c-d).abs()-(a-b).abs())/t).sigmoid()
    return (wgt*(a+b)+(1-wgt)*(c+d))/2-z
```


## module2 · EdgeOffset（边缘重心偏移）

结构假设为分割边界偏离局部纹理轮廓。计算特征边缘与分数边缘的窗口重心差，用一阶平移展开校正分数。相对 DySample 的坐标学习，用两种边缘的重心差和分数梯度估计位移效应，保留固定插值。 这一差异需与原机制做等预算对照。

- 优先实验采用仅按特征边缘锐化，统计边界带错位。固定其他开关关闭，同病例比较分层误差。
- 风险为纹理边缘可能与解剖边界无关。初步创新性评为一般，验证难度中等，需独立标注或按真值构建误差分层。计算风险中，展开 9 点邻域，注意多类显存峰值。
- 若目标分层未改善、容量匹配对照同样有效或 HD95 恶化，则不保留该机制主张。

以下为投影之后、限幅之前的实际运算。t 为对应 scale，数值稳定项和邻域大小按算子定义固定。

```python
def correction(self, score: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
    t = self.scale
    s = score
    # 排除池化窗外的无效位置，图像边缘按实际采样数归一。
    def avg(x, k=3):
        return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)
    # 计算特征边缘与分数边缘的窗口重心差，用一阶平移展开校正分数
    def grad(x):
        p = F.pad(x,(1,1,1,1),mode='replicate')
        return (p[:,:,1:-1,2:]-p[:,:,1:-1,:-2])/2,(p[:,:,2:,1:-1]-p[:,:,:-2,1:-1])/2
    gx,gy = grad(s)
    a,b = grad(embedding)
    feature = (a.abs()+b.abs()).mean(1,True)
    edge = gx.abs()+gy.abs()
    def center(x):
        p = F.unfold(F.pad(x,(1,1,1,1),mode='replicate'),3).reshape(*x.shape[:2],3,3,*x.shape[-2:])
        mass = p.sum((2,3))+t*0.01
        return (p[:,:,:,2]-p[:,:,:,0]).sum(2)/mass,(p[:,:,2]-p[:,:,0]).sum(2)/mass
    x,y = center(feature)
    u,v = center(edge)
    return (u-x)*gx+(v-y)*gy
```

## 参数与复现

两处投影的计算与空间面积、输入通道和 width 成正比。所有候选共享相同的投影参数预算，统计操作开销不同。参数、计算量见 [实测](implementation_report.md)。可覆盖 width、gain、scale 以及原训练参数，范围见 [README](README.md)。小于原编码器可接受范围或不能逐级对齐的输入不保证整网可用。
