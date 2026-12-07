# 多种子训练队列

项目根目录执行 `CUDA_DEVICE=0 RESEARCH_A=1 RESEARCH_B=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678`；在 sh/ 目录执行 `bash ./run_seed_queue.sh synapse 2222 3407 5678`。默认脚本内部 nohup 后台启动，不需要额外 nohup、&、mkdir logs 或重定向。队列日志、PID 文件和训练日志统一位于项目根目录 logs/。QUEUE_FOREGROUND=1 可前台调试。允许重复种子，每个种子退出后再启动下一种子。

Synapse 可通过环境变量覆盖 CONDA_BASE、CONDA_ENV_PREFIX、IMG_SIZE（默认224，正32倍数）、BATCH_SIZE（默认16）、BASE_LR（默认1e-4）、SUPERVISION（默认mutation）、KERNEL_SIZES（默认"1 3 5"，正奇数列表）、MAX_EPOCHS 等。直接 Python 默认 batch_size=16，论文值6可显式设置。测试读取训练配置。
