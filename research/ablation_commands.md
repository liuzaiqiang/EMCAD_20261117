# 统一命令
在克隆的目标分支根目录执行。示例中的环境目录按服务器实际配置修改；原仓库的命令行超参均继续有效。默认 PVT 权重目录为项目上四级 pretrained_pth/pvt。
```bash
export CONDA_BASE=/home/lzq/lzqEnvs/miniconda3
export CONDA_ENV_PREFIX="$CONDA_BASE/envs/sld_emcad"
export CUDA_DEVICE=0
use_module1=0 use_module2=0 bash sh/run_seed_queue.sh synapse 2222 3407 5678
use_module1=1 use_module2=0 bash sh/run_seed_queue.sh synapse 2222 3407 5678
use_module1=0 use_module2=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
use_module1=1 use_module2=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
```
显式超参示例（不要同时在同一张GPU开多个队列）：
```bash
use_module1=1 use_module2=1 module1_width=8 module1_gain=0.1 module1_window=3 module1_eps=0.01 module2_gain=0.1 module2_window=3 module2_eps=0.05 module2_temperature=0.5 \
IMG_SIZE=224 BATCH_SIZE=16 MAX_EPOCHS=300 BASE_LR=1e-4 OPTIMIZER=adamw WEIGHT_DECAY=0.0001 NUM_WORKERS=8 RESUME_ENABLED=1 RESUME_SAVE_EVERY=75 \
SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=6 SYNAPSE_TOPK_DICE_THRESHOLD=84.10 SAVE_LAST=0 \
bash sh/run_seed_queue.sh synapse 2222 3407 5678
CKPT=/absolute/path/to/best.pth bash sh/start_test_synapse.sh
```
```bash
# ACDC
use_module1=1 use_module2=1 IMG_SIZE=224 BATCH_SIZE=12 MAX_EPOCHS=400 BASE_LR=1e-4 bash sh/run_seed_queue.sh acdc 2222 3407 5678
CKPT=/absolute/path/to/best.pth bash sh/start_test_acdc.sh
# Polyp: Kvasir, ClinicDB, ColonDB, ETIS, BKAI （名称必须与实际目录一致）
DATASET_NAME=ClinicDB use_module1=1 use_module2=1 IMG_SIZE=352 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=1e-4 bash sh/run_seed_queue.sh polyp 2222 3407 5678
DATASET_NAME=ClinicDB CKPT=/absolute/path/to/best.pth bash sh/start_test_polyp.sh
# ISIC: DATA_ROOT 是 target 父目录，不重复追加 ISIC2017
DATASET_NAME=ISIC2017 DATA_ROOT="$(realpath ../../../../data/isic/target)" use_module1=1 use_module2=1 IMG_SIZE=352 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=1e-4 bash sh/run_seed_queue.sh isic 2222 3407 5678
DATASET_NAME=ISIC2017 DATA_ROOT="$(realpath ../../../../data/isic/target)" CKPT=/absolute/path/to/best.pth bash sh/start_test_isic.sh
# BUSI
use_module1=1 use_module2=1 IMG_SIZE=256 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=1e-4 bash sh/run_seed_queue.sh busi 2222 3407 5678
CKPT=/absolute/path/to/best.pth bash sh/start_test_busi.sh
# Cell: DSB18 / EM
DATASET_NAME=DSB18 use_module1=1 use_module2=1 IMG_SIZE=256 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=1e-4 bash sh/run_seed_queue.sh cell 2222 3407 5678
DATASET_NAME=DSB18 CKPT=/absolute/path/to/best.pth bash sh/start_test_cell.sh
# 同一训练剩余种子（重复原所有显式训练参数，保留 resume_snapshots 目录）
use_module1=1 use_module2=1 RESUME_FROM=/absolute/path/to/resume_latest.pth bash sh/run_seed_queue.sh synapse 3407 5678
```
测试可显式加 use_module1=1 use_module2=1；未写则由 config.json 自动恢复；任务间不要复用错误种子的权重。完整续训逻辑、默认保存频率、Top-N 均保持原分支。
