# 261208_MIS_xsxy_ljbc

## 研究问题
前景占比小、稀疏响应被背景平均淹没。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：稀少响应提取（LGAG 前处理跳连）；B：漏检证据补偿（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 用解码器给出空间软选择分数，利用温度化空间权重提取非均匀区域统计，并与普通均值作差，替代全局编码字典。B 基于预测的低占据特征代理与局部相对强度联合提取漏检证据，以卷积残差补充；与 PraNet 类别预测反向注意力不同。没有真实类别面积输入或测试标签。

## 文献归因
A：Context Encoding (CVPR 2018) https://openaccess.thecvf.com/content_cvpr_2018/html/Zhang_Context_Encoding_for_CVPR_2018_paper.html

B：PraNet (MICCAI 2020) https://link.springer.com/book/10.1007/978-3-030-59725-2?page=2

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。
