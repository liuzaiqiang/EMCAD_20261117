# 261208_MIS_bjpz_knxl

## 研究问题
边界定位不准确及局部难分割区域。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：边界偏移校正（LGAG 前处理跳连）；B：困难像素细炼（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 根据编码器局部边缘和解码器语义预测限幅偏移，仅对高局部差异位置作特征采样校正；区别于 SegFix 在输出掩膜处依据方向纠正标签。B 不采用 PointRend 的离散点选择及迭代渲染，而是由特征差异学习稠密难度权重，以局部深度卷积校正难区域。两者在隐空间处理边界定位和细节恢复。

## 文献归因
A：SegFix (ECCV 2020) https://www.microsoft.com/en-us/research/publication/segfix-model-agnostic-boundary-refinement-for-segmentation/

B：PointRend (CVPR 2020) https://openaccess.thecvf.com/content_CVPR_2020/html/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.html

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。使用 grid_sample 的候选需额外检查 CUDA 反向确定性。
