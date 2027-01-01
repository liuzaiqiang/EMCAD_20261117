# 270101_scaleescape_softbracket 实现和证据

对照 2a60ab7c61231c41ad9aeb2729c32005c5d0f980。复用 261230 的双开关接入框架及启动脚本，在 lib/research_module1.py 与 lib/research_module2.py 实现本对算子。sh/research_options.sh 读取小写环境变量并校验，进入 argparse、research_kwargs、EMCADNet 条件导入与实例化。train_isic/busi 和 Cell 沿用共享入口。配置落盘到 config.json，测试按权重配置恢复，冲突报错。续训比较忽略未启用的研究字段，保留原恢复逻辑，Windows 复制后用可写句柄同步。运行见 [六类命令](ablation_commands.md)。

## 本对模板实测

2027-01-01，在同一 Python 进程逐对加载与分支同源的独立模块，切换测试所用模块名和配置标识。每对 4 项 unittest 均通过，无跳过。可在任一分支根目录运行 python -m unittest discover -s tests -p test_research_modules.py -v 复查。

- 单模块在 9×11、5×6、1×1 上覆盖 1/4/9 类、有限值、序列化与 train/eval，一般尺寸验证非零参数梯度。
- 固定种子 31，从 git show 读取基线 networks.py，PVTv2-B0、随机初始化、2×1×64×96。00 键、权重和缓冲一致，严格载入历史结构的随机权重，四头 eval 输出零容差一致。10、01、11 检查模块存在性和原参数、合成 CE 反传及 AdamW 步进。另做 11 的 CUDA FP16 自动混合精度前后向。
- 作者 cal_params_flops，PVTv2-B2、9 类、CUDA 1×3×224×224、无预训练，width 16/8。下列依次为作者 FLOPs(G) 和参数(M)。THOP 未完整计入函数式池化、FFT、逐元素和展开等，不能据此推断等耗时。

```
00  flops: 4.28757817, params: 26.772623, Total params: : 26.7726
10  flops: 4.288380986, params: 26.789023, Total params: : 26.7890
01  flops: 4.28920889, params: 26.773152, Total params: : 26.7732
11  flops: 4.290011706, params: 26.789552, Total params: : 26.7896
```

## 共享链路验证及边界

以下额外测试只在 scaleescape_edgeoffset 代表实现执行。Windows、RTX 3060 Laptop、PyTorch 1.11.0+cu113。12 数据集模拟 Conda 和训练/测试进程，捕获两颗种子及单权重 argv，逐组用真实 argparse 解析第一颗种子和测试参数共 24 组。覆盖非法开关、缺权重、非零退出码和停止队列。bash -n 及十个训练测试入口 --help 通过。Top-N 另通过原 300 轮模拟。

ACDC 真数据 B0、64×64、batch 2、每轮 1 个 batch 和 1 个验证体，首轮保存后退出，恢复到第 2 轮 global_step=2，单 best.pth 测试 1 例生成 CSV。Synapse 用两张真实训练切片与 12 个合成验证体运行 1 轮，测试阈值 0、保留数 2，生成历史 CSV/JSONL、候选权重和 resume_latest.pth。均为独立目录，未用预训练。未运行正式训练、全数据测试或验证真实历史权重文件。

本机 MedPy 0.4.0 首轮 pytest 为 15 通过、1 项 ASSD 不一致。按 tests/test_synapse_surface.py 使用独立 MedPy 0.5.2 后 16 项通过。未改表面距离实现。BandLedger 在 torch 1.11 出现复数转实数反传警告，对 context 另做双精度 3×4 和 5×5 gradcheck 均通过。正式环境仍须核实依赖与显存。无性能提升结论。

## 与基线逐文件差异

A 为新增，M 为修改。

```
M	lib/experiment_paths.py
M	lib/networks.py
A	lib/research_module1.py
A	lib/research_module2.py
A	lib/research_options.py
A	lib/research_pair.py
M	lib/resume_training.py
A	research/README.md
A	research/ablation_commands.md
A	research/architecture_overview.md
A	research/branch_matrix.md
A	research/code_analysis.md
A	research/experiment_plan.md
A	research/implementation_report.md
A	research/innovation_design.md
A	research/launchers/test.env.example
A	research/launchers/test_single_pth.sh
A	research/launchers/train.env.example
A	research/launchers/train_seeds.sh
A	research/launchers/启动与覆盖说明.md
A	research/related_work.md
A	research/results_template.csv
A	sh/research_options.sh
M	sh/start_test_acdc.sh
M	sh/start_test_busi.sh
M	sh/start_test_isic.sh
M	sh/start_test_polyp.sh
M	sh/start_test_synapse.sh
M	sh/start_train_acdc.sh
M	sh/start_train_busi.sh
M	sh/start_train_isic.sh
M	sh/start_train_polyp.sh
M	sh/start_train_synapse.sh
M	test_acdc.py
M	test_busi.py
M	test_isic.py
M	test_polyp.py
M	test_synapse.py
A	tests/test_research_modules.py
M	train_acdc.py
M	train_polyp.py
M	train_synapse.py
M	utils/acdc_utils.py
M	utils/polyp_utils.py
```
