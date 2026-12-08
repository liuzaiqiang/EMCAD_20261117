# 261208_MIS_tdtl_kjkx

## 研究问题
背景纹理造成假阳性。以同配置 baseline 为参照，提高 Dice、降低 HD95 是待验证目标。

## 两模块机制与差异
A：通道条件滤波（LGAG 前处理跳连）；B：空间可信校正（MSCB 后处理解码特征、参考原跳连）。三级各自实例化。A 将编码器均值与解码器局部高频能量构成双描述，用二维输入一维卷积学习通道权重，以中心化权重做残差；不是 ECA 单路 GAP。B 比较解码局部响应和跳连局部响应，在缺乏跨路支持时以平滑残差修正，取代 BA-Net 边界辅助任务。A 抑制通道干扰，B 抑制空间干扰。

## 文献归因
A：ECA-Net (CVPR 2020) https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_ECA-Net_Efficient_Channel_Attention_for_Deep_Convolutional_Neural_Networks_CVPR_2020_paper.html

B：BA-Net (Medical Image Analysis 2022) https://pubmed.ncbi.nlm.nih.gov/35231851/

属于文献启发的重新设计，非官方复现；未证明20%差异或投稿创新性，不能承诺每个模块涨点。

## 实验
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不实例化、不执行相应模块。00 同种子基线参数和输出一致为测试目标。GAIN 默认0.65，范围[0,1]，可环境变量覆盖，训练记录、测试 auto 恢复。原12数据集入口、默认损失、划分、作者 cal_params_flops 口径、逐轮 Dice、Top-N 保留。报告00/10/01/11多种子 Dice/HD95、器官及病例指标、失败案例；THOP 可能遗漏函数式计算。test_vol 参与选模，不应称为独立确认测试。未实测真实数据/CUDA；固定结构常量不是可调超参。使用 grid_sample 的候选需额外检查 CUDA 反向确定性。
