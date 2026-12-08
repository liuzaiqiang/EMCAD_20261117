# 261208_MIS_xmbkj_fxyj

## 研究问题
小器官和小病灶漏分割。目标：相较同配置 baseline 提高 Dice、降低 HD95；没有实际训练结果，不能保证单模块涨点。

## 模块与改造
A：小目标空洞聚合（LGAG 前，处理原跳连）；B：反向遗漏挖掘（MSCB 后，处理解码输出、参考原跳连）。三级解码各独立实例化。A：并行深度卷积 dilation 1/2/3，用局部解码条件预测像素级尺度分配；不同于 CaraNet CFP+轴向注意力链，直接将尺度竞争用于跳连残差。B：解码特征产生占据代理而非真实类别预测，在低占据但有跳连对比证据的位置修正；不同于 PraNet 从分割概率反向注意力逐级细化，使用类别无关的特征代理并保留残差。A 捕获尺度变化，B 补充遗漏。

## 文献归因
- A：CaraNet (Journal of Medical Imaging, 2023) https://pubmed.ncbi.nlm.nih.gov/36820234/
- B：PraNet (MICCAI 2020) https://doi.org/10.1007/978-3-030-59725-2_26
以上为设计灵感，不是原论文官方复现；实际差异描述见上，未证明相较所有既有工作存在20%结构差异或论文新颖性。

## 训练与验证
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不创建、不执行对应模块；00 与基线同种子参数/输出一致是测试目标。GAIN 默认 .65，范围[0,1]，通过同名环境变量覆盖；配置持久化，测试 auto 恢复。12数据集共享模型，原划分、损失默认值、作者 cal_params_flops、逐轮 Dice 和 Top-N 保留。先用相同种子比较00/10/01/11，再多种子报告均值±标准差、病例/器官 Dice、HD95、ASD及失败案例。Synapse test_vol 参与选模，属于探索性评估，不应声称独立确认性测试。THOP 可能遗漏函数式计算。固定结构常量不等同可调超参。无真实数据/CUDA训练保证。
