# 261208_cdxzz_cytp_fix3: 语义支持的细节补偿 + 跨尺度残差共识

从原分支 3da661072b4072ef7d1a4d38c98634409abba6ef 派生。原分支不修改。两个模块仍只在 decoder 的原位置启用；A/B=0 时不创建相应模块、参数或 buffer，不执行相应 forward。保留原训练损失、数据协议、Top-N、评估公式、日志、启动/监督机制，不提供基于测试标签的后处理。

该分支是研究假设，不保证 Dice 或 HD95 达到特定值。当前共享 test_vol 的历史数据已用于探索方案，不能称为独立确认性测试。后续应在训练集内部独立验证或预先固定方案后使用独立测试集；报告所有种子和 00/10/01/11 消融。不更改既有 18/12 协议。

## 启动

原有 .sh 参数及命令沿用。新增参数由环境变量覆盖；训练写 config.json 的 research_options，测试自动恢复，显式覆盖若与 checkpoint 不一致则报错。只有启用的模块才校验参数。原分支有创新模块的 checkpoint 不可当作新分支 checkpoint 测试，需重新训练。

```bash
RESEARCH_A=1 RESEARCH_B=1 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 BASE_LR=0.0001 SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=5 SYNAPSE_TOPK_DICE_THRESHOLD=84.1 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_hd95_refiners.py'
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_research_ablation.py'
```

新增参数见 lib/research_pair.py 的 SETTINGS（默认值、下界、上界）。A/B_GAIN 是最大外层残差系数，TEMP 为门控温度，FLOOR 为软门控下限或保留原学习权重的比例；额外参数由对应分支定义。固定的池化尺度是结构设计。训练与推理都采用相同选项。仅使用二维通用特征处理，兼容 Synapse、ACDC 及原仓库二分类数据集入口。无全图成对距离矩阵、无额外 HD 距离变换、不改预测标签。

## 相关工作与归因

- Rahman et al., EMCAD, CVPR 2024 (https://github.com/SLDGroup/EMCAD)：基础网络。
- Takikawa et al., Gated-SCNN, ICCV 2019 (https://research.nvidia.com/labs/toronto-ai/GSCNN/)：形状与语义门控相关思想；本实现不是其官方结构。
- Karimi & Salcudean, Reducing the Hausdorff Distance in Medical Image Segmentation With CNNs, IEEE TMI 2020 (https://pubmed.ncbi.nlm.nih.gov/31329113/)：降低边界距离误差的研究动机；本实现并非该文损失函数。
以上为关联工作而非新颖性证明，投稿前需要更完整查新。
