# 跨服务器启动与稳定性

## 启动（从项目根目录）
```bash
CONDA_BASE="/home/lzq/lzqEnvs/miniconda3" \
CONDA_ENV_PREFIX="/home/lzq/lzqEnvs/miniconda3/envs/sld_emcad" \
CUDA_DEVICE=0 BATCH_SIZE=16 NUM_WORKERS=8 RESEARCH_A=1 RESEARCH_B=1 \
bash sh/run_seed_queue.sh synapse 2222 2222
```
默认整条队列 nohup 后台运行，立即报告队列 PID、日志、退出码文件。无需额外 nohup；允许同卡多个队列、重复种子。QUEUE_FOREGROUND=1 可前台诊断。启动脚本默认使用 CONDA_ENV_PREFIX/bin/python，PYTHON_BIN 仍可显式覆盖；训练/测试统一启用 faulthandler。
队列日志 logs/seed_queue_*.log；同名 .pid 为队列 PID，同名 .exit_code 为最终退出状态。每个训练/测试目录内 *.pid 为真实 Python PID、supervisor.pid 为监督进程 PID、*.exit_code 为真实 Python 退出状态。单次启动成功仅代表进程已启动，不保证训练完成。退出码 137 可能是 SIGKILL/OOM，139 为段错误，143 为 SIGTERM；系统 SIGKILL 或重启也可能使监督器无法落盘。
```bash
tail -f "$(ls -t logs/seed_queue_*.log | head -n 1)"
tail -f "$(ls -t logs/train_Synapse_*.log | head -n 1)"
```
Synapse 完整体积验证默认 VAL_NUM_WORKERS=0，可显式覆盖；训练 NUM_WORKERS 默认值不变。NPZ/HDF5 使用上下文管理器关闭；首个 batch 日志定位 loss、backward、optimizer 边界。SAVE_ERROR_MAPS=0 仅关闭扩展错误图，不影响统计。SAVE_PNG 与 SAVE_VOLUMES 保持原语义。保留模型结构、损失数学定义、原划分、Top-N、已有超参。硬件或系统级故障仍需查看内核日志。
