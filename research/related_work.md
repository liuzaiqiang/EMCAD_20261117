# 相关工作与机制边界

论文标题与作者以 arXiv 元数据、会议页面、作者官方仓库或出版社页面为准。下表使用论文实际 venue。早于近五年的条目用于定位已有机制。CCF 目标用于规划投稿和实验质量，未逐刊套用名录版本。来源访问日期为 2026-12-30。CVF Open Access 在本机部分请求返回 403，EMCAD 等通过 arXiv、会议门户或作者仓库交叉核验。

| 工作 | 核心机制及适用范围 | 与本研究的关系和开销区别 |
| --- | --- | --- |
| Rahman、Munir、Marculescu，**EMCAD: Efficient Multi-scale Convolutional Attention Decoding for Medical Image Segmentation**，CVPR 2024。[论文](https://arxiv.org/abs/2405.06880) · [会议](https://cvpr.thecvf.com/virtual/2024/poster/30814) · [代码](https://github.com/SLDGroup/EMCAD) | 在四级解码使用轻量多核深度卷积、通道和空间注意力及大核分组跳连门 | 固定的解码主线与对照。A 校正最粗网格的区域语义，B 校正原生最后一头。原 MSCB、EUCB、LGAG 覆盖局部多尺度、上采样和跳连筛选 |
| Rahman、Marculescu，**LoMix: Learnable Weighted Multi-Scale Logits Mixing for Medical Image Segmentation**，NeurIPS 2025。[论文](https://arxiv.org/abs/2510.22995) · [会议](https://neurips.cc/virtual/2025/loc/san-diego/poster/119650) · [代码](https://github.com/SLDGroup/LoMix) | 学习多个尺度输出和混合输出的监督权重，论文的用法不增加推理开销 | 同样使用 EMCAD 的直接相关工作。本设计保持四头监督定义，B 在末级分类网格进行可在推理时复现的校正。应报告 B 的实际推理额外耗时 |
| Saikat Roy 等，**MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation**，MICCAI 2023。[出版社](https://doi.org/10.1007/978-3-031-43901-8_39) · [代码](https://github.com/MIC-DKFZ/MedNeXt) | 针对三维医学影像的大核 ConvNeXt 模块与残差重采样；训练可用梯度检查点 | 提供卷积尺度与上下文对照。这里保留现有 2D 切片协议和原重采样，额外开销集中在最粗特征与末级 logits |
| Hatamizadeh、Tang、Nath、Yang、Myronenko、Landman、Roth、Xu，**UNETR: Transformers for 3D Medical Image Segmentation**，WACV 2022。[论文](https://arxiv.org/abs/2103.10504) · [代码](https://github.com/Project-MONAI/research-contributions/tree/main/UNETR) | Transformer 编码 3D 图像块，多个中间层跳连到 CNN 解码器，保留体数据上下文 | 说明跨尺度语义的作用范围。这里 A 只使用同一张 2D 切片的粗特征，缺乏层间体素语义，需要独立评估体表面的误差 |
| Chen、Fu、Gu、Yan、Harada、Huang，**Frequency-aware Feature Fusion for Dense Image Prediction**，2024 年 arXiv 版本。[论文](https://arxiv.org/abs/2408.12879) · [代码](https://github.com/Linwei-Chen/FreqFusion) | 自适应低通、高通与偏移重采样联合修正特征融合。论文指出区域震荡与边界位移两个不同问题 | 为两层机制动机提供依据。本设计不复制学习滤波核或偏移生成器。最接近的仓库分支包含 FreqFusion 与 PointRend 组合，已列入去重检查 |
| Liu、Lu、Fu、Cao，**Learning to Upsample by Learning to Sample**，ICCV 2023。[论文](https://arxiv.org/abs/2308.15085) · [代码](https://github.com/tiny-smart/dysample) | 学习采样坐标，使用 PyTorch 原生采样算子避开动态卷积内核 | 仓库已有多条 DySample 分支。本设计使用原 EMCAD 重采样，候选的额外计算位于原生离散网格 |
| Yuan、Xiaokang Chen、Xilin Chen、Wang，**Object-Contextual Representations for Semantic Segmentation**，ECCV 2020。[论文及后续标题版本](https://arxiv.org/abs/1909.11065) · [代码](https://github.com/HRNet/HRNet-Semantic-Segmentation/tree/HRNet-OCR) | 用受监督对象区域原型及像素到对象关系聚合上下文，开销取决于类别/区域数 | 交叉格点原型改成互斥支持、类别无关且无新增监督；局部对手原型使用末级同网格的邻域对手，属于不同的尺度、支持域和回写规则 |
| Kirillov、Wu、He、Girshick，**PointRend: Image Segmentation as Rendering**，CVPR 2020。[论文](https://arxiv.org/abs/1912.08193) · [代码](https://github.com/facebookresearch/detectron2/tree/main/projects/PointRend) | 按预测不确定度选择点，再用细尺度特征迭代更新；精细度与点预算相关 | 仓库已多次使用 PointRend。B 不重采样标签或点，计算量随原生网格位置、通道和类别数变化 |
| Wang、Girshick、Gupta、He，**Non-local Neural Networks**，CVPR 2018。[论文](https://arxiv.org/abs/1711.07971) | 通过全位置加权聚合获得全局特征，稠密关联随位置数二次增长 | 相关扩散的先例。当前以去自环、两跳和更新方向一致性作为技术差异；应与一次和两次无约束非局部传播对照 |
| Huang、Yang、Lang、Deng，**Decorrelated Batch Normalization**，CVPR 2018。[论文](https://arxiv.org/abs/1804.08450) | 用 batch 统计执行白化，研究 PCA 轴交换和 ZCA 稳定性 | 子空间收缩使用按样本、保均值的二次协方差软收缩，成本集中在低维投影；协方差抑制思想已有先例 |

## 仓库去重证据

盘点远程 288 个分支名。阅读了 `261216_ddxx_*` 的代表设计、`261226_replace_edgeflux_signagree` 的替换设计和组合表，以及 `261209_yycyjz_gpdchf`、`261212_zxjhjz_zjccbc` 代表分支。已识别的重复方向包括原图引导的子像素补偿、邻域插值、光度保边通量、双向成对支撑、三尺度曲率、跨层协方差、EUCB 相位与通量替换、LGAG 标准差拒绝、DySample/PointRend、FreqFusion。当前配对无相同分支名或已读材料中的同机制组合。共享局部统计、亲和、原型和图传播的历史工作仍需在论文中直接引用及做机制对照。

改动比例缺少统一计量方法，采用可核验的算子、支持集、控制量、回写方式和机制实验来呈现差异。分支是候选假设，论文创新性还需相关工作细读和配对结果确认。
