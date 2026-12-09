# 基线代码审计

基准：261208_baseline @ 437d6ffffa1e824b086f89b2d706467a941c7eb0。本次只读访问远程；无法读取用户服务器工作区/未跟踪文件、实际 CUDA 或已下载权重。容器不能解析 github.com，CPU torch 2.10.0，无 CUDA、timm、thop、medpy、albumentations；项目要求 timm 0.6.12、albumentations 1.1.0 等，具体安装见 sh/install_sld_emcad.sh。

- lib/networks.py：EMCADNet，单通道先经过 Conv1x1+BN+ReLU 转 3 通道；PVTv2-B0/B1/B2/B3/B4/B5 或 ResNet。PVT-B2 为默认，编码输出从浅至深 C=64,128,320,512。
- lib/decoders.py：MSDC、MSCB、EUCB、LGAG、CAB、SAB。未发现单独命名 MSRF 的模块。深层 CAB→SAB→MSCB；每级 EUCB→LGAG 门控 skip→相加→CAB→SAB→MSCB。
- 输入 B×1/3×224×224；PVT-B2 x1 至 x4 为 B×64×56×56、B×128×28×28、B×320×14×14、B×512×7×7。352 和 256 同理（32 的倍数）。四个头输出 [p4,p3,p2,p1]，固定比例 32,16,8,4 上采样。原架构对非 32 倍数输入可能有尺寸限制，不擅自修复。
- A 在 LGAG 输出之后恢复候选 skip 残差；B 在 MSCB 输出之后处理局部结构。每级 C 从现有 out_head.in_channels 获得，不写死 PVT-B2 通道。均保持原 BCHW。
- Synapse train_synapse.py→trainer.py，9 类、224、18/12 划分；每轮 test_vol Dice，Top-N 完整指标和 checkpoint 保存保留。ACDC train_acdc.py/utils/acdc_utils.py，4 类。Polyp train_polyp.py/utils/polyp_utils.py；ISIC、BUSI 复用该训练入口的模型构造，替换数据加载与协议；Cell 复用 Polyp 的 Shell。二分类使用单通道 logits。
- train/test 入口 argparse；默认 AdamW、恒定学习率；Synapse/ACDC CE+Dice，二分类 structure loss。保留 437d6ff 的显式超参数覆盖、增强、评估及预训练加载。PVT 权重从 PRETRAINED_DIR 按 encoder 名称读取；测试严格加载 checkpoint，config.json 恢复结构。
- Shell 通过 sh/run_seed_queue.sh 依次执行指定种子，支持重复种子；每次训练独立目录和项目根 logs。此次不修改队列、Top-N、训练循环和数据集划分。
- 数据默认项目上四级 data/ 和 pretrained_pth/pvt；服务器上检查绝对路径、18/12 清单、原始权重与 GPU。
- 复杂度仍调用作者 utils/utils.py:cal_params_flops（THOP），不改该函数；其统计可能漏计 functional pooling、差分、逐元素等运算，须同时报告实测耗时/显存及解析增量。
