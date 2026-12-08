# 261208_MIS_zbdw_fwdc

## 研究问题
相似组织位置混淆与定位偏移。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：坐标差异定位（LGAG 前处理跳连）；B：方位对比校正（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 以跨路行列统计差作为坐标描述，独立学习双轴有符号残差权重；不同于 Coordinate Attention 单路平均池化后两个权重相乘。B 比较行列去均值后的位置对比，利用学习权重做方位条件残差，不复制 Strip Pooling 的空间聚合。无硬编码左右器官位置，位置机制可能对翻转和域移敏感。

## 文献归因
A：Coordinate Attention (CVPR 2021) https://doi.org/10.1109/CVPR46437.2021.01350

B：Strip Pooling (CVPR 2020) https://doi.org/10.1109/CVPR42600.2020.00406

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。
