# 261208_MIS_kjsy_nrcz

## 研究问题
上采样与跳连之间的局部空间错位。目标：相较同配置 baseline 提高 Dice、降低 HD95；没有实际训练结果，不能保证单模块涨点。

## 模块与改造
A：空间采样对齐（LGAG 前，处理原跳连）；B：内容重组校正（MSCB 后，处理解码输出、参考原跳连）。三级解码各独立实例化。A：依据跳连和解码的差异预测限幅二维偏移，在同分辨率压缩跳连采样，并以采样差值作残差；区别于 DySample 的低分辨率预测子像素上采样。B：由跳连与解码联合生成局部3种候选权重（原位置、3×3深度卷积、5×5深度卷积），做重组残差；区别于 CARAFE 逐位置预测 k² 重组核并上采样。A 空间对齐，B 修正重组后的局部信息。

## 文献归因
- A：DySample (ICCV 2023) https://doi.org/10.1109/ICCV51070.2023.00554
- B：CARAFE (ICCV 2019) https://openaccess.thecvf.com/content_ICCV_2019/html/Wang_CARAFE_Content-Aware_ReAssembly_of_FEatures_ICCV_2019_paper.html
以上为设计灵感，不是原论文官方复现；实际差异描述见上，未证明相较所有既有工作存在20%结构差异或论文新颖性。

## 训练与验证
```bash
RESEARCH_A=1 RESEARCH_B=1 CUDA_DEVICE=0 SEED=2222 BATCH_SIZE=16 MAX_EPOCHS=300 bash sh/start_train_synapse.sh
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_research_ablation.py
```
A/B=0 不创建、不执行对应模块；00 与基线同种子参数/输出一致是测试目标。GAIN 默认 .65，范围[0,1]，通过同名环境变量覆盖；配置持久化，测试 auto 恢复。12数据集共享模型，原划分、损失默认值、作者 cal_params_flops、逐轮 Dice 和 Top-N 保留。先用相同种子比较00/10/01/11，再多种子报告均值±标准差、病例/器官 Dice、HD95、ASD及失败案例。Synapse test_vol 参与选模，属于探索性评估，不应声称独立确认性测试。THOP 可能遗漏函数式计算。固定结构常量不等同可调超参。无真实数据/CUDA训练保证。
