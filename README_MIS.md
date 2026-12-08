# 261208_MIS_bjyg_yzlb

## 研究问题
模糊边界及轮廓破碎。目标：相较同配置 baseline 提高 Dice、降低 HD95；没有实际训练结果，不能保证单模块涨点。

## 模块与改造
A：边界语义门控（LGAG 前，处理原跳连）；B：异向轮廓补偿（MSCB 后，处理解码输出、参考原跳连）。三级解码各独立实例化。A：从跳连压缩特征提取水平、垂直高频，解码语义预测两方向权重，残差补偿；不同于 Gated-SCNN 独立形状流，本方案在每个 LGAG 前进行双方向、内容条件化特征修正。B：用编码器局部极差与解码器边界卷积联合产生软门控；不同于 BA-Net 额外边界监督头，直接在 MSCB 后修正特征，无额外标签。A 保留轮廓、B 恢复融合后边界。

## 文献归因
- A：Gated-SCNN (ICCV 2019) https://openaccess.thecvf.com/content_ICCV_2019/html/Takikawa_Gated-SCNN_Gated_Shape_CNNs_for_Semantic_Segmentation_ICCV_2019_paper.html
- B：BA-Net (Medical Image Analysis 2022) https://pubmed.ncbi.nlm.nih.gov/35231851/
以上为设计灵感，不是原论文官方复现；实际差异描述见上，未证明相较所有既有工作存在20%结构差异或论文新颖性。

## 训练与验证
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不创建、不执行对应模块；00 与基线同种子参数/输出一致是测试目标。GAIN 默认 .65，范围[0,1]，通过同名环境变量覆盖；配置持久化，测试 auto 恢复。12数据集共享模型，原划分、损失默认值、作者 cal_params_flops、逐轮 Dice 和 Top-N 保留。先用相同种子比较00/10/01/11，再多种子报告均值±标准差、病例/器官 Dice、HD95、ASD及失败案例。Synapse test_vol 参与选模，属于探索性评估，不应声称独立确认性测试。THOP 可能遗漏函数式计算。固定结构常量不等同可调超参。无真实数据/CUDA训练保证。
