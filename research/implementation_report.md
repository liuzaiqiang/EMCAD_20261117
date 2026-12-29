# 实现与验证报告

## 修改文件

- `lib/research_module1.py` 和 `lib/research_module2.py` 各实现本分支一个独立模块。`lib/research_pair.py` 记录机制标识。`lib/research_options.py` 负责参数校验、测试恢复和完整断点的兼容比较。
- `lib/networks.py` 新增两个条件接入点。`lib/experiment_paths.py` 新增消融分组目录。`lib/resume_training.py` 保留活动模块标识用于严格续训，旧 baseline 配置可按原协议比较。Windows 快照同步使用可写文件句柄，断点格式、保存时机、原子发布、快照选择和恢复时序沿用基线。
- `train_{acdc,polyp,synapse}.py`、`test_{acdc,busi,isic,polyp,synapse}.py` 及 `utils/{acdc,polyp}_utils.py` 接通三组模型构造函数和六类数据入口的配置。BUSI、ISIC、Cell 复用既有二分类入口。
- `sh/research_options.sh`、`sh/start_train_{acdc,busi,isic,polyp,synapse}.sh` 和对应的五个 `start_test_*.sh` 接通统一环境变量。Cell 委托 Polyp。现有顺序队列、日志和 Synapse Top-N 训练评估路径沿用基线。
- `tests/test_research_modules.py` 是新增的 PyTorch/配置回归测试。`research/` 提供设计、数据流、试验协议与命令。

## 运行结果

| 检查 | 实际结果 |
| --- | --- |
| 模块单测 | 合成样本使用一、四、九类，奇偶矩形和 1×1 网格，前向、状态字典、有效空间形状下的非零有限梯度、train/eval 通过 |
| 四档模型 | PVTv2-B0 灰度输入 64×96。00 严格读取来自基线代码的状态字典，四个 logits 逐元素一致；10/01/11 正确启用并训练一个合成步 |
| 混合精度 | RTX 3060 Laptop 上与 PVTv2-B0 在 11 状态做 CUDA FP16 autocast，输出和研究模块梯度均为有限值 |
| 配置 | 测试从配置恢复机制与超参，显式冲突或启用态分支不匹配被拒绝，兼容旧基线配置 |
| Bash | 全部 sh 通过 `bash -n`。用 12 个临时数据目录与参数捕获器执行双 seed 队列及单权重 launcher。验证了开关、超参数、目录分组、训练失败退出码和非法开关。真实模型运行见下段 |
| 原仓库测试 | 代表分支 pytest 15 个通过，原有 `test_synapse_surface` 在 ASSD 上失败。在未编辑的 2a60ab7 上复现同一差值约 0.002304，所检查的 HD95 部分相同。该评估实现沿用基线 |

`crossfitproto_rivalproto` 是代表端到端 smoke。RTX 3060 Laptop、真实 ACDC、PVTv2-B0、64×64、随机初始化，一个训练 batch、一个验证病例，写出 best.pth 与 resume_latest.pth。用 best.pth 恢复 11 配置后读一个测试病例，写出指标 CSV。另用完整断点从 epoch 1 恢复到 epoch 2，global_step 从 1 到 2。测试前关闭用户 site，使用环境的 NumPy 1.22.4，避免用户级 NumPy 1.26.4 与 MedPy 0.3.0 的 np.bool 兼容问题。其他组合实际做了上表的模型级验证，正式多数据集训练和配对 Dice/HD95 仍待运行。

Synapse 用同一代表组合和两个真实训练切片做一批更新，再用含 8 类前景的 12 个合成体执行原 Top-N 入榜。观察到完整病例评估、带器官指标命名的单权重、CSV、JSONL、manifest 和 resume_latest.pth。一个真实验证病例先用于下限检查，原入榜逻辑按规则拒绝不足 12 病例的配置。Windows 上使用短运行目录避开原长权重名叠加断点子目录后的长度限制。

## 原作者复杂度测量

同一环境下执行原作者 `utils.utils.cal_params_flops`，PVTv2-B2，9 类，一张三通道 224×224 CUDA 输入，A 宽度 16，B 宽度 8。THOP 公式使用作者值 / 1e9，不乘 2。函数式池化、张量乘法等可能未进入 THOP，实测耗时和显存作为单独的评估项。

| 开关 | Params M | 作者 FLOPs G |
| --- | ---: | ---: |
| 00 | 26.772623 | 4.28757817 |
| 10 | 26.789023 | 4.288380986 |
| 01 | 26.773152 | 4.28920889 |
| 11 | 26.789552 | 4.290011706 |

执行命令见 [启动脚本](ablation_commands.md)。获取基线回归的 Git 历史时，浅克隆需包含新分支的父提交。
