# 四种统一实验命令（在仓库根目录）
下面以 Synapse 为例；保持原始脚本参数、默认值和 TopN。替换环境路径为本机实际路径。
```bash
module1=0 module2=0 nohup bash sh/run_seed_queue.sh synapse 2222 3407 5678 > /dev/null 2>&1 < /dev/null &
module1=1 module2=0 nohup bash sh/run_seed_queue.sh synapse 2222 3407 5678 > /dev/null 2>&1 < /dev/null &
module1=0 module2=1 nohup bash sh/run_seed_queue.sh synapse 2222 3407 5678 > /dev/null 2>&1 < /dev/null &
module1=1 module2=1 nohup bash sh/run_seed_queue.sh synapse 2222 3407 5678 > /dev/null 2>&1 < /dev/null &
```
**不要同时在同一 GPU 启动以上四行。** 逐个实验执行或使用不同 GPU。可显式覆盖 CUDA_DEVICE、CONDA_BASE、CONDA_ENV_PREFIX、BATCH_SIZE、MAX_EPOCHS、BASE_LR、OPTIMIZER、SCHEDULER、SYNAPSE_TOPK_ENABLED、SYNAPSE_TOPK_SIZE、SYNAPSE_TOPK_DICE_THRESHOLD、SAVE_LAST 等。新参数 MODULE1_WIDTH=4 (2..16)、MODULE1_GAIN=0.1、MODULE2_WINDOW=3 (3/5/7/9)、MODULE2_GAIN=0.1，gain 范围 (0,1]。
队列 dataset key：synapse/acdc/polyp/busi/isic/cell；后面四类可按原脚本指定 DATASET_NAME，例如 Kvasir、ISIC2018、DSB18。
测试：CKPT=/absolute/path/to/checkpoint.pth bash sh/start_test_synapse.sh；其他入口使用对应 start_test_*.sh；默认读取 config.json，无需重复指定 module1/module2。
