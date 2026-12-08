# 261208_MIS_fcbz_lxjd

## 研究问题
超声散斑或局部噪声造成异常预测。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：方差保真降噪（LGAG 前处理跳连）；B：邻域稳健聚合（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 根据编码和解码局部方差估计相对噪声，选择收缩残差，不是原 BlurPool 固定低通下采样。B 采用四个邻域方向，以与解码中心的绝对差和跳连梯度共同决定稳健重组权重，而非 CARAFE 学习 k² 上采样核。A 减少噪声，B 恢复被扰乱的局部特征。

## 文献归因
A：Making Convolutional Networks Shift-Invariant Again (ICML 2019) https://proceedings.mlr.press/v97/zhang19a.html

B：CARAFE (ICCV 2019) https://openaccess.thecvf.com/content_ICCV_2019/html/Wang_CARAFE_Content-Aware_ReAssembly_of_FEatures_ICCV_2019_paper.html

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。
