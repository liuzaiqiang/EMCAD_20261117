# 270101_bandledger_edgeoffset

同一分割错误可来自区域语义和轮廓定位两环。先检验“周期纹理盖过低频区域线索”，再检验“分割边界偏离局部纹理轮廓”。A 作用于解码之前，B 可单独处理原始 EMCAD 的末级输出。若 11 不优于较好的单模块，需报告负交互，不主张两者协同。依据是 [基线](code_analysis.md) 中的固定融合与上采样路径及 [相关工作](related_work.md) 对区域一致性和边界位移的分析，尚无本项目的误差分布实证。

### 连接与初始化

A 接收 x4，形状为 B×C4×H/32×W/32，输出同形。令 z=P(x4)，回写 x4 + gain·Q(tanh(context(z)))。P 与 Q 为 1×1 投影，Q 无偏置且标准差为 0.01/√width。原 MSCB 对局部多核进行混合，A 在其前读出专门统计量。小幅初始化降低破坏预训练表征的风险。

B 接收 d1 和原生末头 logits，形状分别为 B×C1×H/4×W/4、B×K×H/4×W/4。嵌入 e=tanh(P(d1))，校正系数为 gain·sigmoid(Q(e))，Q 的偏置初始为 −2。将 correction(s,e) 先 tanh 再乘系数并加回原分数，多类在校正前和限幅后分别减类别均值，单类直接使用前景分数。保持原四头损失与 ×4 插值。B 无法恢复原生网格已彻底丢失的信息。


## module1 · BandLedger（频带能量分配）

结构假设为周期纹理盖过低频区域线索。按径向频率分离能量，以高低频能量份额调制零直流的反向频带残差。相对 GFNet 的学习滤波器，按当前样本径向能量份额生成去直流残差。 这一差异需与原机制做等预算对照。

- 优先实验采用固定高频衰减，检查纹理区假阳性。固定其他开关关闭，同病例比较分层误差。
- 风险为频域周期边界引入振铃。初步创新性评为一般，验证难度中等，需独立标注或按真值构建误差分层。计算风险中，FFT 约 O(N log N)，保留复数缓冲。
- 若目标分层未改善、容量匹配对照同样有效或 HD95 恶化，则不保留该机制主张。

以下为投影之后、限幅之前的实际运算。t 为对应 scale，数值稳定项和邻域大小按算子定义固定。

```python
def context(self, z: torch.Tensor) -> torch.Tensor:
    t = self.scale
    # 按径向频率分离能量，以高低频能量份额调制零直流的反向频带残差
    h,w = z.shape[-2:]
    f = torch.fft.fft2(z,norm='ortho')
    r = torch.fft.fftfreq(h,device=z.device)[:,None].square()+torch.fft.fftfreq(w,device=z.device).square()
    high = r/(r+t/16)
    power = f.abs().square()
    share = (power*high).sum((2,3),True)/(power.sum((2,3),True)+1e-6)
    return torch.fft.ifft2(f*(share-high)*(r>0),norm='ortho').real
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
