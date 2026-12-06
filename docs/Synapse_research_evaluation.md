# Synapse 科研评估与权重命名

仅修改 Synapse 的评估、保存和启动链路，不改变 EMCADNet、CAA、CEPA、面积自适应损失、训练超参或 train.txt/test_vol.txt。Top-N 保持原门槛、严格 Dice 排名、淘汰逻辑。Python 默认 N=10/83.90%，shell 默认 N=7/84.20%。SAVE_LAST=0 默认关闭，开启后另存最终轮。实际保存权重文件包含总体 Dice（%）、HD95（体素网格单位）、各器官 Dice（%），两位小数。原本的 best.pth 替换为带指标的 best_epoch 文件；历史路径见 synapse_saved_checkpoints.jsonl。

每轮对 test_vol 完整病例只推理一次，在实验目录下创建当轮压缩临时缓存，存储 uint8 掩码、混淆矩阵、流式置信统计；正常退出自动删除。候选/最佳/last 共享该缓存及一次完整指标与诊断计算；若最后一轮同时入榜，两个命名角色共享权重内容。缓存有额外磁盘 I/O 和压缩开销，不在 RAM 保留所有病例。异常 SIGKILL 可能留下隐藏临时目录，只在任务完全停止后手动清理。保存时不额外生成全量 PNG/NIfTI；独立测试可生成。

每轮 epoch_organ_dice.csv；每次保留权重 checkpoint_evaluations/epoch_XXX/research_diagnostics；独立测试 outputs/research_diagnostics、per_sample.csv、metrics_summary.json。包括混淆矩阵、病例-器官、切片-器官（重叠与计数指标）、尺寸分组与分布、连接域、边界距离/远 FP、NSD、置信度、错误地图、排行榜及日志。每个器官选最差非空切片作 FP/FN 图。RESEARCH_BASELINE_CSV 指向基线 per_case_organ.csv 时以 dataset/case/class/GT hash/shape 对齐比较；也可离线运行 research_diagnostics.py --baseline ... --current ... --out ...。历史被淘汰权重删除，诊断文件保留。

距离使用安装脚本固定的 MedPy 0.5.2 单位网格规则，不假设物理毫米；NSD 是边界体素计数版本（非 surfel 面积加权），容差2；远 FP >3；高置信 >=0.9；体积为体素数量，尺寸按 GT 占全体素比例分组。原作者空类 Dice/HD95 特殊值保留用于排名和论文可比性；诊断统一 Dice 与未定义表面指标分别输出，不把未定义值解释成完美分割。test_vol 既用于选择也用于报告，不能声称是独立无泄漏测试。

独立测试默认保留 PNG/NIfTI；SAVE_PNG=0 可跳过全量染色；SAVE_NII=0 同时跳过全量 PNG/NIfTI，不影响科研指标和 FP/FN 错误图。REPEAT_BENCHMARK=1 才额外执行原速度专项前向测试。测试进程独立 PID，exit_code.txt 记录退出状态；137/139/143 分别提示排查 SIGKILL、SIGSEGV、SIGTERM。评估 DataLoader workers=0，Figure 和 H5 及时关闭，表面距离裁剪串行计算，TEST_CPU_THREADS 默认1。不能保证排除主机 OOM、GPU 硬件或外部终止。训练 DataLoader workers 不变。

验证命令（项目虚拟环境）：python -m unittest discover -s tests -p 'test_synapse*.py'；另需实际 Synapse 数据和 GPU 完成端到端验证。
