# 261208_MIS_jbdz_qytj

## 研究问题
低对比度组织与背景混淆。目标：相较同配置 baseline 提高 Dice、降低 HD95；没有实际训练结果，不能保证单模块涨点。

## 模块与改造
A：局部对比增强（LGAG 前，处理原跳连）；B：区域统计校正（MSCB 后，处理解码输出、参考原跳连）。三级解码各独立实例化。A：局部均值方差归一化而非固定边缘算子，结合解码语义门控保留低对比度响应。B：用解码器预测两组软空间权重，从原跳连提取两个内容原型，以当前位置相似性回写残差；不同于原 Context Encoding 全局编码字典，采用跨路空间原型且逐位置恢复。A 增强弱局部差异，B 增加区域内一致性。

## 文献归因
- A：CTO (Medical Image Analysis 2025) https://www.sciencedirect.com/science/article/pii/S1361841525001628
- B：Context Encoding (CVPR 2018) https://openaccess.thecvf.com/content_cvpr_2018/html/Zhang_Context_Encoding_for_CVPR_2018_paper.html
以上为设计灵感，不是原论文官方复现；实际差异描述见上，未证明相较所有既有工作存在20%结构差异或论文新颖性。

## 训练与验证
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不创建、不执行对应模块；00 与基线同种子参数/输出一致是测试目标。GAIN 默认 .65，范围[0,1]，通过同名环境变量覆盖；配置持久化，测试 auto 恢复。12数据集共享模型，原划分、损失默认值、作者 cal_params_flops、逐轮 Dice 和 Top-N 保留。先用相同种子比较00/10/01/11，再多种子报告均值±标准差、病例/器官 Dice、HD95、ASD及失败案例。Synapse test_vol 参与选模，属于探索性评估，不应声称独立确认性测试。THOP 可能遗漏函数式计算。固定结构常量不等同可调超参。无真实数据/CUDA训练保证。
