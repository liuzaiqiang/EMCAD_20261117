# 可核验的相关工作与归因

以下是机制层面的候选动机，不声称复制这些论文，也不以代码百分比推断学术新颖性。尚未逐篇复现、遍历所有后续工作或定量核对 FLOPs。

|论文|发表|论文/代码|与设计关系及局限|
|---|---|---|---|
|Md Mostafijur Rahman, Mustafa Munir, Radu Marculescu, EMCAD: Efficient Multi-scale Convolutional Attention Decoding for Medical Image Segmentation|CVPR 2024|https://doi.org/10.1109/CVPR52733.2024.01118 ; https://github.com/SLDGroup/EMCAD|基线已有多尺度深度卷积、通道/空间门控，不再堆同类 attention。|
|Haonan Wang, Peng Cao, Jiaqi Wang, Osmar R. Zaiane, UCTransNet: Rethinking the Skip Connections in U-Net from a Channel-wise Perspective with Transformer|AAAI 2022|https://arxiv.org/abs/2109.04335 ; https://github.com/McGregorWwww/UCTransNet|指出编码解码 skip 不兼容；使用通道 Transformer。候选改为 LGAG 后丢弃残差的局部证据校正，无 Transformer。|
|Huang et al., FaPN: Feature-Aligned Pyramid Network for Dense Image Prediction|ICCV 2021|https://doi.org/10.1109/ICCV48922.2021.00090 ; https://github.com/EMI-Group/FaPN|特征对齐/选择；候选不预测采样偏移、不改几何对齐，关注门控后的残差。|
|Qin et al., FcaNet: Frequency Channel Attention Networks|ICCV 2021|https://doi.org/10.1109/ICCV48922.2021.00082 ; https://github.com/cfzd/FcaNet|频域通道注意力；候选使用空间局部低通/差分，不做 DCT 通道压缩。|
|Xu et al., PIDNet: A Real-Time Semantic Segmentation Network Inspired by PID Controllers|CVPR 2023|https://doi.org/10.1109/CVPR52729.2023.01871 ; https://github.com/XuJiacong/PIDNet|独立边界分支用于缓解 overshoot；候选在原 MSCB 后直接有限邻域修正，不新增三分支。|
|Fan et al., PraNet: Parallel Reverse Attention Network for Polyp Segmentation|MICCAI 2020|https://arxiv.org/abs/2006.11392 ; https://github.com/DengPingFan/PraNet|反向注意利用预测图；候选使用门控丢弃的 feature 而非预测概率反掩膜。|
|Karimi, Salcudean, Reducing the Hausdorff Distance in Medical Image Segmentation With Convolutional Neural Networks|TMI 2020|https://doi.org/10.1109/TMI.2019.2930068|说明区域与表面距离目标不同；本设计不引入其损失，HD95 改善是假设。|
|PFESA: FFT-based Parameter-Free Edge and Structure Attention for Medical Image Segmentation|MICCAI 2025|https://papers.miccai.org/miccai-2025/0689-Paper3694.html|近期频率 skip refinement；需重点排查 dpyytj、gpdchf、dsccxf 的相似性。候选无 FFT，用局部差分和可学习残差。作者/官方代码尚未核验。|
|CENet: Context Enhancement Network for Medical Image Segmentation|MICCAI 2025|https://papers.miccai.org/miccai-2025/0141-Paper2882.html|PVTv2、差分边缘增强及跨层融合，主题高度相近；必须重点对照。作者/官方代码尚未核验。|
|Boundary-enhanced sparse transformer for generalizable and accurate medical image segmentation|Scientific Reports 2025|https://www.nature.com/articles/s41598-025-33686-0|频域稀疏注意和梯度引导 decoder，候选无稀疏 attention，直接有限邻域残差。作者/官方代码尚未核验。|
|DeShiftNet: a deformable-shifted cross-attention network for lightweight and robust organoid image segmentation|BMC Bioinformatics 2026|https://doi.org/10.1186/s12859-026-06454-8|直接扩展 EMCAD MSCAM，关注对齐及边界；候选不改 MSCAM 本体、不使用 deformable sampling。作者/官方代码尚未核验。|

计算代价：上述论文的实际 FLOPs 与任务/输入不同，尚未逐项核验，不填猜测数值。候选的解析参数增量见 innovation_design.md；最终统一以 EMCAD 原作者统计接口输出和实测为准。
