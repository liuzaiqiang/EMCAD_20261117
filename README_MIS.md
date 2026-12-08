# 261208_MIS_zxly_tdzl

## 研究问题
细长组织和血管轮廓断裂。目标：相较同配置 baseline 提高 Dice、降低 HD95；没有实际训练结果，不能保证单模块涨点。

## 模块与改造
A：轴向连贯增强（LGAG 前，处理原跳连）；B：条带支撑重建（MSCB 后，处理解码输出、参考原跳连）。三级解码各独立实例化。A：水平与垂直深度条带卷积，由双路逐像素方向权重选择；与坐标注意力的轴向全局池化后相乘不同，采用局部方向卷积竞争。B：分别从跳连提取行、列均值作为长轴上下文，用解码器判断支撑方向并以减去局部背景的方式写回。与 Strip Pooling 的单路上下文聚合不同，跨路方向支撑和局部残差重建。

## 文献归因
- A：Coordinate Attention (CVPR 2021) https://doi.org/10.1109/CVPR46437.2021.01350
- B：Strip Pooling (CVPR 2020) https://doi.org/10.1109/CVPR42600.2020.00406
以上为设计灵感，不是原论文官方复现；实际差异描述见上，未证明相较所有既有工作存在20%结构差异或论文新颖性。

## 训练与验证
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不创建、不执行对应模块；00 与基线同种子参数/输出一致是测试目标。GAIN 默认 .65，范围[0,1]，通过同名环境变量覆盖；配置持久化，测试 auto 恢复。12数据集共享模型，原划分、损失默认值、作者 cal_params_flops、逐轮 Dice 和 Top-N 保留。先用相同种子比较00/10/01/11，再多种子报告均值±标准差、病例/器官 Dice、HD95、ASD及失败案例。Synapse test_vol 参与选模，属于探索性评估，不应声称独立确认性测试。THOP 可能遗漏函数式计算。固定结构常量不等同可调超参。无真实数据/CUDA训练保证。
