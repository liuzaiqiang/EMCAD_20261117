# 机制来源与差异

2027-01-01 核对以下 arXiv 摘要与作者信息。会议、代码入口供复查，未复现实验或逐一审计仓库。按正式 venue 或所读预印本标注，不据此推断录用概率。

| 工作 | 核心机制及适用范围 | 与本研究的关系和开销区别 |
| --- | --- | --- |
| Rahman、Munir、Marculescu，**EMCAD: Efficient Multi-scale Convolutional Attention Decoding for Medical Image Segmentation**，CVPR 2024。[论文](https://arxiv.org/abs/2405.06880) · [会议](https://cvpr.thecvf.com/virtual/2024/poster/30814) · [代码](https://github.com/SLDGroup/EMCAD) | 在四级解码使用轻量多核深度卷积、通道和空间注意力及大核分组跳连门 | 固定的解码主线与对照。A 校正最粗网格的区域语义，B 校正原生最后一头。原 MSCB、EUCB、LGAG 覆盖局部多尺度、上采样和跳连筛选 |
| Rahman、Marculescu，**LoMix: Learnable Weighted Multi-Scale Logits Mixing for Medical Image Segmentation**，NeurIPS 2025。[论文](https://arxiv.org/abs/2510.22995) · [会议](https://neurips.cc/virtual/2025/loc/san-diego/poster/119650) · [代码](https://github.com/SLDGroup/LoMix) | 学习多个尺度输出和混合输出的监督权重，论文的用法不增加推理开销 | 同样使用 EMCAD 的直接相关工作。本设计保持四头监督定义，B 在末级分类网格进行可在推理时复现的校正。应报告 B 的实际推理额外耗时 |
| Hatamizadeh、Tang、Nath、Yang、Myronenko、Landman、Roth、Xu，**UNETR: Transformers for 3D Medical Image Segmentation**，WACV 2022。[论文](https://arxiv.org/abs/2103.10504) · [代码](https://github.com/Project-MONAI/research-contributions/tree/main/UNETR) | Transformer 编码 3D 图像块，多个中间层跳连到 CNN 解码器，保留体数据上下文 | 说明跨尺度语义的作用范围。这里 A 只使用同一张 2D 切片的粗特征，缺乏层间体素语义，需要独立评估体表面的误差 |
| Chen、Fu、Gu、Yan、Harada、Huang，**Frequency-aware Feature Fusion for Dense Image Prediction**，2024 年 arXiv 版本。[论文](https://arxiv.org/abs/2408.12879) · [代码](https://github.com/Linwei-Chen/FreqFusion) | 自适应低通、高通与偏移重采样联合修正特征融合。论文指出区域震荡与边界位移两个不同问题 | 为两层机制动机提供依据。本设计不复制学习滤波核或偏移生成器。最接近的仓库分支包含 FreqFusion 与 PointRend 组合，已列入去重检查 |
| Liu、Lu、Fu、Cao，**Learning to Upsample by Learning to Sample**，ICCV 2023。[论文](https://arxiv.org/abs/2308.15085) · [代码](https://github.com/tiny-smart/dysample) | 学习采样坐标，使用 PyTorch 原生采样算子避开动态卷积内核 | 仓库已有多条 DySample 分支。本设计使用原 EMCAD 重采样，候选的额外计算位于原生离散网格 |
| Rao、Zhao、Zhu、Lu、Zhou，Global Filter Networks for Image Classification，NeurIPS 2021。[论文](https://arxiv.org/abs/2107.00645) · [代码](https://github.com/raoyongming/GFNet) | 频域可学习全局滤波，FFT 随网格近线性对数增长 | BandLedger 由样本频带能量确定残差，其他 A 使用空间统计。原方法关注分类，迁移到医学边界需验证振铃 |
| Wu、Zheng、Zhang、Huang，Fast End-to-End Trainable Guided Filter，CVPR 2018。[论文](https://arxiv.org/abs/1803.05619) · [代码](https://github.com/wuhuikai/DeepGuidedFilter) | 以局部线性模型进行联合上采样，窗口统计可高效实现 | LocalFit 在同一分辨率估计中心回归残差并用方差控制，外观失配仍有风险 |
| Shit 等，clDice — A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation，CVPR 2021。[论文](https://arxiv.org/abs/2003.07311) · [代码](https://github.com/jocpae/clDice) | 软骨架与连通性损失，成本受细化迭代次数影响 | 细结构对照。RidgeHold 和 SoftBracket 都不计算骨架，无拓扑保证，训练损失保持基线 |

## 去重和证据范围

生成前检查了 318 个远程分支名，抽读 261216_ddxx_dyzlhs_gzdncf 的浅层守恒与原图引导插值方案、261226_replace_edgeflux_signagree 的 EUCB/LGAG 替换矩阵及 261230 系列原型与邻域校正。当前组合与这些材料中已识别的组合不同。未穷举审查所有分支实现或全部论文。沿用 261230 的插点、投影、门控及工程接口，差异集中于 context 与 correction 的证据计算。相同插点和超参数调整不计贡献。没有公认的百分比查新尺度，不能认定已达到全网 20% 差异。正式投稿前按各设计列出的最近机制追溯原始方法和后续变体。
