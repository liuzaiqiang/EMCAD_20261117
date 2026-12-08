# 261208_MIS_gpdz_pdxz

## 研究问题
纹理与有效边界难区分。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：高频低频分治（LGAG 前处理跳连）；B：频带动态选择（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 用局部低通差分获得空间高频、低频，解码特征能量条件选择，不复现 FcaNet DCT 通道描述。B 对解码特征的3、5、7尺度带通差分做逐像素竞争，而非 SK 的全局通道核选择。两阶段保留真正有语义支撑的结构纹理。

## 文献归因
A：FcaNet (ICCV 2021) https://doi.org/10.1109/ICCV48922.2021.00082

B：Selective Kernel Networks (CVPR 2019) https://doi.org/10.1109/CVPR.2019.00060

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。
