# 261208_MIS_lpcx_lkxz

## 研究问题
多尺度轮廓不一致和锯齿状边界。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：拉普拉斯层次细化（LGAG 前处理跳连）；B：轮廓方向协证（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 从3/7局部均值差构造拉普拉斯式两层空间频带，利用解码局部结构选择残差；不同于 BA-Net 的多任务边界标签，纯特征细化。B 根据编码/解码水平和垂直差分的有符号一致性控制深度卷积补偿，区别于 CTO 固定显式算子与整体融合架构。A 提取多尺度轮廓，B 用跨路方向证据筛选边界。

## 文献归因
A：BA-Net (Medical Image Analysis 2022) https://pubmed.ncbi.nlm.nih.gov/35231851/

B：CTO (Medical Image Analysis 2025) https://www.sciencedirect.com/science/article/pii/S1361841525001628

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。
