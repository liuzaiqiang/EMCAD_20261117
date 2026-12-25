# 相关工作与分支去重

以 arXiv 公开元数据和摘要确认下列论文身份，并查验其中列出的官方实现地址。CVF 站点在当前环境的直连曾返回 403。以下比较限于明确可识别的机制与公开实现线索，发表 venue 与 CCF 分级分开处理。

| 已有机制与文献 | 结构关系、开销与差异 | 来源 |
|---|---|---|
| Md Mostafijur Rahman、Mustafa Munir、Radu Marculescu，EMCAD: Efficient Multi-scale Convolutional Attention Decoding for Medical Image Segmentation，CVPR 2024 | MSCB 并行深度卷积、CAB/SAB 和 LGAG 完成解码细化，EUCB 使用先上采样再卷积。本文候选替换两个明确插槽，原四个深监督头继续可直接对照。 | [论文](https://arxiv.org/abs/2405.06880) · [官方代码](https://github.com/SLDGroup/EMCAD) |
| Wenze Liu、Hao Lu、Hongtao Fu、Zhiguo Cao，Learning to Upsample by Learning to Sample，ICCV 2023 | 通过学习采样坐标并以网格采样替代动态重组核，具轻量优势。本文保持固定相位几何，部分变体约束父格点均值，检验的是子像素残差分配。 | [论文](https://arxiv.org/abs/2308.15085) · [官方代码](https://github.com/tiny-smart/dysample) |
| Linwei Chen、Ying Fu、Lin Gu、Chenggang Yan、Tatsuya Harada、Gao Huang，Frequency-aware Feature Fusion for Dense Image Prediction，TPAMI，2024 在线发表 | 通过自适应低通、高通和 offset resampling 分别处理类内不一致与边缘。本文门以固定局部窗口计算两路统计，学习对象是通道门的仿射校准，避免重组核与坐标偏移，但对严重错位边界的适应能力受限。 | [IEEE](https://ieeexplore.ieee.org/document/10648934) · [论文](https://arxiv.org/abs/2408.12879) · [官方代码](https://github.com/Linwei-Chen/FreqFusion) |
| Jieneng Chen、Yongyi Lu、Qihang Yu、Xiangde Luo、Ehsan Adeli、Yan Wang、Le Lu、Alan L. Yuille、Yuyin Zhou，TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation，2021 初版预印本 | Transformer 提供全局上下文，U-Net 型 decoder 融合编码细节。本文固定原 EMCAD 编码器和下游层来控制变量，局部统计无法替代长程建模。 | [论文](https://arxiv.org/abs/2102.04306) · [官方代码](https://github.com/Beckschen/TransUNet) |
| Jiaqi Wang、Kai Chen、Rui Xu、Ziwei Liu、Chen Change Loy、Dahua Lin，CARAFE: Content-Aware ReAssembly of FEatures，ICCV 2019 | 内容依赖的邻域重组核。与 conservblend 的内容依赖性相关，本方案用轴向残差加权和格点约束，无重组邻域核。 | [论文](https://arxiv.org/abs/1905.02188) · [OpenMMLab 算子](https://mmcv.readthedocs.io/en/latest/api/generated/mmcv.ops.CARAFE.html) |
| Wenzhe Shi、Jose Caballero、Ferenc Huszár、Johannes Totz、Andrew P. Aitken、Rob Bishop、Daniel Rueckert、Zehan Wang，Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network，CVPR 2016 | 在粗网格计算并重排到细网格是已有原语。本项目使用这个原语组织相位，验证的是具体残差约束，不以 pixel shuffle 本身主张创新。 | [论文](https://arxiv.org/abs/1609.05158) |
| Ozan Oktay、Jo Schlemper、Loic Le Folgoc 等，Attention U-Net: Learning Where to Look for the Pancreas，2018 预印本 | 高层门控浅层信号，和原 LGAG 的研究动机相关。本文引入局部两路结构统计来替换空间注意力投影，但仍在同类门控框架内。 | [论文](https://arxiv.org/abs/1804.03999) |
| Haonan Wang、Peng Cao、Jiaqi Wang、Osmar R. Zaïane，UCTransNet: Rethinking the Skip Connections in U-Net from a Channel-wise Perspective with Transformer，AAAI 2022 | 通道维 Transformer 融合多尺度 encoder 特征，并以通道注意力缩小语义间隔。本文直接用相邻 decoder 和 skip 的局部统计调节连接，代价较低，但缺少跨全部编码阶段的相关性建模。 | [论文](https://arxiv.org/abs/2109.04335) · [官方代码](https://github.com/McGregorWwww/UCTransNet) |
| Hoel Kervadec、Jihene Bouchtiba、Christian Desrosiers、Eric Granger、Jose Dolz、Ismail Ben Ayed，Boundary loss for highly unbalanced segmentation，MIDL 2019 版 | 用距离图和轮廓优化处理区域尺度不平衡。它修改损失，可作为小目标评估动机。本文使用原损失，改变传播特征，可隔离是否由解码结构带来影响。 | [论文](https://arxiv.org/abs/1812.07032) · [官方代码](https://github.com/LIVIAETS/surface-loss) |

所有 269 个远端跟踪引用扫描名称、分支头描述和 `lib/`、`research/`、`docs/` 文件路径。重点复核已存在的 DySample/PointRend、FreqFusion 路线，以及 `261110_nrgz_dtgsyLGAG`、`261109_nrgz_jgywljodSkiprh`、频率跳连与 `research_skip.py`。这些分支中可见动态感受野、分频重组或在原已接受分量上加入校正。这里的两个插槽同时采用固定格点相位重建与统计门替换。分支文件和标题筛查不能证明所有历史方法或全球代码的语义唯一性，predictres 与结构纹理方法的重叠应重点复核。
