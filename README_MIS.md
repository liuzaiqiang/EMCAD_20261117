# 261208_MIS_rxtc_qylt

## 研究问题
器官内部孔洞及区域不连续。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：软形态填充（LGAG 前处理跳连）；B：区域连通扩散（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 使用局部最大池化再最小池化形成特征闭运算候选，根据语义预测逐通道权重。区别于 CascadePSP 掩膜逐级细化，本模块在隐空间对可学习投影做残差形态修正，不作测试后处理。B 根据跳连边缘与解码局部语义产生扩散门控，限制跨边缘的区域填充；区别于 BA-Net 边界监督，采用特征门控扩散。A 提供填洞候选，B 减少区域断裂。

## 文献归因
A：CascadePSP (CVPR 2020) https://openaccess.thecvf.com/content_CVPR_2020/html/Cheng_CascadePSP_Toward_Class-Agnostic_and_Very_High-Resolution_Segmentation_via_Global_and_CVPR_2020_paper.html

B：BA-Net (Medical Image Analysis 2022) https://pubmed.ncbi.nlm.nih.gov/35231851/

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。使用 grid_sample 的候选需额外检查 CUDA 反向确定性。
