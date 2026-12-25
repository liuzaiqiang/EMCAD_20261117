# EMCAD 解码替换实验

每个研究分支固定一个相位重建方案与一个跳连证据方案，沿用基线的六类入口、12 个数据集、手动 seed 队列、Synapse Top-N 和完整断点恢复。

1. 在原训练机激活项目使用的 `sld_emcad` 环境。用 `CONDA_BASE`、`CONDA_ENV_PREFIX`、`PYTHON_BIN` 指向已有安装。新装、兼容 CUDA 12.1 的 NVIDIA 训练机可运行项目已有的 `bash sh/install_sld_emcad.sh`，参考环境为 Python 3.10.20 和 PyTorch 2.5.1+cu121。新增模块仅依赖 PyTorch。
2. 为各系列提供原格式数据、划分清单和预训练权重。数据根和正式启动命令见 [ablation_commands.md](ablation_commands.md)。
3. 从 [分支矩阵](branch_matrix.md) 选择一个组合，统一以 `use_module1`、`use_module2` 取 0 或 1 启动。训练默认两项关闭。测试默认恢复 checkpoint 的配置，显式给出的开关或新超参数若与保存值不符会立即失败。
4. `module1_strength` 范围 (0,1]，默认 1。 `module2_temperature` 为正值，默认 1。 `module2_window` 为 ≥3 奇数，默认 3。可用正浮点参数 `module1_scale_floor` 与 `module2_epsilon` 显式设置通量幅值下限和门控统计稳定常数，默认各为 0.01。其他参数及默认值沿用原脚本。精确续训需要同一分支、同一数据/seed/配置，设置 `RESUME_FROM=/…/resume_latest.pth`。新运行目录保留源运行。
5. 脚本创建独立的 `baseline`、`module_a`、`module_b`、`module_ab` 路径，打印 `RUN_OUTPUT` 和日志位置。单权重测试写入 checkpoint 目录下独立的 `test_results/`。直接启动器默认等待任务并返回其退出码，设置 `WAIT_FOR_RESULT=0` 恢复异步启动。种子队列始终自行等待并处理失败。

[架构](architecture_overview.md) · [基线审计](code_analysis.md) · [机制与风险](innovation_design.md) · [实验计划](experiment_plan.md) · [文献](related_work.md) · [实现与测试](implementation_report.md) · [结果表](results_template.csv)
