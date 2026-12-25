# 基线代码审计

基于远程 `261216_baseline_supportDdxx` 的 `2a60ab7c61231c41ad9aeb2729c32005c5d0f980`。从空白工作区单独 clone，首次状态干净。历史 `437d6ff` 增加优化器和调度器覆盖，`b85eeb4` 增加完整续训，`c8ae3cc` 增加保存开关，当前提交采用每个运行目录原子覆盖最新完整 checkpoint。

- `lib/networks.py` 构造 PVTv2 B0–B5 或 ResNet18/34/50/101/152。灰度走已有 1→3 Conv/BN/ReLU，RGB 直接进入骨干。基于骨干顺序匹配四级通道。PVTv2 B0 浅到深 32/64/160/256，B1–B5 为 64/128/320/512。ResNet BasicBlock 为 64/128/256/512，Bottleneck 为 256/512/1024/2048。
- 在 H、W 为 32 倍数时，浅到深步长 4/8/16/32。网络输出深到浅四个 [B,K,H,W] logits，K 在 Synapse/ACDC/二分类分别为 9/4/1。原版二倍上采样和逐级加法依赖准确的二倍尺度对齐。实验保留原数据尺寸约束。PVTv2 对最小输入还受 spatial-reduction 卷积核约束。
- `lib/decoders.py` 深层 CAB → SAB → MSCB。每个浅层用 EUCB 做最近邻×2、深度卷积和点投影，以粗解码输出 g 门控同尺度编码器 x（LGAG），相加后再经过 CAB/SAB/MSCB。MSCB 由扩通道、MSDC 多尺度深度卷积、加和或拼接、shuffle、回投影与残差组成。代码中无独立 MSRF，MSCAM 是这组注意力/卷积操作的概念名。
- `train_synapse.py` 构造模型给 `trainer.py`。训练读切片 NPZ，测试读整例 H5，基线旋转/翻转、缩放后以 CE+Dice 进行多输出监督。候选以基线验证 Dice 规则进入 Top-N，完整距离指标及轨迹沿用原实现。Synapse 训练入口直接要求 CUDA 和合法 `n_gpu`。
- `train_acdc.py`/`test_acdc.py` 经 `utils/acdc_utils.py`，读取 ACDC 列表和切片/病例，以多输出 CE+Dice 训练、体积重建并按器官汇总。验证和正式测试列表独立。
- `train_polyp.py`/`test_polyp.py` 经 `utils/polyp_utils.py`。Polyp、BUSI、ISIC、Cell 共享二分类核心入口。BUSI/ISIC 替换数据和参数适配函数，Cell 通过 shell 复用 Polyp。二分类默认结构损失，以边界加权 BCE 与 IoU 组合。几何增强、resize、归一化、各系列的 mask 解码、阈值和输出尺度沿用基线。Polyp 可使用多尺度训练，现有实现在每次放缩时对齐 32 的倍数。
- shell 激活已有 Conda 环境，以显式 CLI 传参，创建唯一运行目录、配置、训练日志和 PID。手动种子队列 source 单次启动器并等待真实 PID。优化器、调度器、数据增强、选模规则、评估聚合均来自基线参数，按数据集系列配置，详见原 `HYPERPARAMETER_OVERRIDES.md`。
- PVTv2 的 ImageNet 初始化读取 `PRETRAINED_DIR/<encoder>.pth`，ResNet 使用其已有 torch model_zoo 路径。完整续训独立于 warm-start，恢复模型、优化器、调度器、AMP、随机状态以及选模轨迹。单权重测试依赖相邻 `config.json`，Synapse 可以显式选择训练配置文件。
