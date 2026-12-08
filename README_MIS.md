# 261208_MIS_dyyt_yjdb

## 研究问题
相邻器官和形似背景之间的混淆。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：多原型语义提取（LGAG 前处理跳连）；B：原型竞争辨别（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 用解码器的3个软位置权重池化跳连原型，再对每个位置检索，替代全局残差字典。B 使用4个软区域、两个路由分别产生上下文，比较正反支持并用学习门控控制冲突；不同于原论文弱监督 CAM 属性挖掘，直接用于全监督解码特征。原型无预设器官标签。

## 文献归因
A：Context Encoding (CVPR 2018) https://openaccess.thecvf.com/content_cvpr_2018/html/Zhang_Context_Encoding_for_CVPR_2018_paper.html

B：Hunting Attributes (CVPR 2024) https://openaccess.thecvf.com/content/CVPR2024/html/Tang_Hunting_Attributes_Context_Prototype-Aware_Learning_for_Weakly_Supervised_Semantic_Segmentation_CVPR_2024_paper.html

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。
