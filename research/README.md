# EMCAD 双模块研究分支

本分支从 `261216_baseline_supportDdxx@2a60ab7c61231c41ad9aeb2729c32005c5d0f980` 派生。候选模块、风险、最接近的相关工作和证伪实验见 [创新设计](innovation_design.md)。已有 60 个组合的共享矩阵见 [分支矩阵](branch_matrix.md)。

1. 使用原 `sh/install_sld_emcad.sh` 或已验证兼容的环境。配置 `CONDA_BASE`、`CONDA_ENV_PREFIX` 和可选 `PYTHON_BIN`。仓库依赖文件规定 NumPy 1.22.4。
2. 从 [启动命令](ablation_commands.md) 选择数据集，填入数据、权重路径以及 GPU。Polyp、ISIC 和 Cell 的子数据集通过 `DATASET_NAME` 选择。
3. `use_module1`、`use_module2` 为 0/1，训练默认 00。四个状态分别落入 `OUTPUT_DIR/baseline`、`module_a`、`module_b`、`module_ab` 下的族目录。恢复历史默认输出根时可能由原目录分组规则提取数据集族名。每次创建独立运行目录。
4. `module1_width`、`module2_width` 默认 16、8，可设 2–128。`module1_gain`、`module2_gain` 默认 0.1、0.25，可设 (0,1]。`module1_scale`、`module2_scale` 默认 1.0，可设 [0.05,20]。用同名小写环境变量覆盖，直调 Python 时用同名长参数。width 是低维表示通道数，gain 是最大残差尺度，scale 调节本分支的距离、温度或归一化，具体见创新设计。EMCAD 原超参数的环境变量见根目录的 `HYPERPARAMETER_OVERRIDES.md`。
5. 训练看 `RUN_OUTPUT` 和启动日志的 `RESEARCH_CONFIG`，逐 seed 由 `run_seed_queue.sh` 等待训练退出。单训练 launcher 默认后台返回，`WAIT_FOR_TRAIN=1` 会等待并转交退出码。测试指定一个 `.pth`，launcher 从相邻 `config.json` 校验开关及模块机制，再在 `test_results/<消融分组>/<运行ID>` 记录结果。可省略测试的双开关，按配置恢复。测试显式覆盖时，值应与该权重一致。
6. 训练续跑设置 `RESUME_FROM=/path/to/resume_latest.pth`，使用原实验参数，目标为新运行目录。队列只把这个路径传给第一颗种子。Synapse 可将 `CKPT` 指向保留的单个 Top-N 权重做测试。
7. 验证当前分支执行 `python -m unittest discover -s tests -p test_research_modules.py -v`。其中 GPU 测试在 CUDA 可用时运行。正式实验报告按 [实验计划](experiment_plan.md) 和 [结果模板](results_template.csv) 记录。

8. 运行环境应对齐 tests/test_synapse_surface.py 指定的 MedPy 0.5.2。requirements.txt 对 medpy 未固定版本。复测前先运行 python -m pip show MedPy。完整命令与可选配置文件见 [统一脚本](launchers/启动与覆盖说明.md)，仅加载自有可信 Bash 配置。
