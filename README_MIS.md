# 261208_MIS_tdqy_jzhr

## 研究问题
多尺度特征通道冗余及重复语义。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：通道去冗余（LGAG 前处理跳连）；B：竞争式互补融合（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 计算压缩跳连的通道相关矩阵、去掉对角线，使用解码通道描述估计冗余的抑制幅度，区别于 UCTransNet 的跨尺度通道 Transformer。B 以两路逐通道归一化竞争权重合成互补特征，以残差方式回写，区别于完整 GA2-Net 门控聚合。A 减少重复语义，B 选择互补信息。

## 文献归因
A：UCTransNet (AAAI 2022) https://doi.org/10.1609/aaai.v36i3.20144

B：GA2-Net (Pattern Recognition 2024) https://www.sciencedirect.com/science/article/pii/S0031320324005636

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。
