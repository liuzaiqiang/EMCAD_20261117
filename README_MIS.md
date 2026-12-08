# 261208_MIS_chxz_mjgt

## 研究问题
器官尺度差异大、固定感受野难适应。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：尺度像素选择（LGAG 前处理跳连）；B：面积感知调谐（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 对3/5/7局部均值残差做逐像素尺度竞争，由两路联合预测，而非 SK 全局通道注意力。B 以可学习的空间占据率代理调节小尺度与大尺度深度卷积的通道融合；区别于 CaraNet 的轴向反向注意力，不依赖实际器官面积或真值标签。A 适配同图局部尺度，B 提供区域级尺度倾向。

## 文献归因
A：Selective Kernel Networks (CVPR 2019) https://doi.org/10.1109/CVPR.2019.00060

B：CaraNet (Journal of Medical Imaging, 2023) https://pubmed.ncbi.nlm.nih.gov/36820234/

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。使用 grid_sample 的候选需额外检查 CUDA 反向确定性。
