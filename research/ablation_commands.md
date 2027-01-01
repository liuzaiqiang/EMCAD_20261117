# 六类数据集启动命令

```bash
export CONDA_BASE=/home/lzq/lzqEnvs/miniconda3
export CONDA_ENV_PREFIX="$CONDA_BASE/envs/sld_emcad"
export PYTHON_BIN=python
export PRETRAINED_DIR=/data/pretrained_pth/pvt
export CUDA_DEVICE=0
export ENCODER=pvt_v2_b2
export OUTPUT_DIR=/runs/emcad_experiment
```

训练命令按给定顺序逐个启动种子。每组的显式参数是可替换示例，正式实验应使用预先约定的配置。省略覆盖值即可使用原 launcher 默认值。各组的 `DATASET_NAME` 取值为 Polyp 的 BKAI、ClinicDB、ColonDB、ETIS、Kvasir，ISIC 的 ISIC2017、ISIC2018，Cell 的 DSB18、EM。命令行前置环境变量不需要全局导出。测试继承 checkpoint 配置，可加双开关做一致性校验。

## 同一数据集的四档消融

下例假设已导出 `ROOT_PATH`、`VOLUME_PATH`、`LIST_DIR` 等 Synapse 路径。同样的双开关适用于下面六类训练命令。

```bash
use_module1=0 use_module2=0 bash sh/run_seed_queue.sh synapse 2222 3407 5678
use_module1=1 use_module2=0 bash sh/run_seed_queue.sh synapse 2222 3407 5678
use_module1=0 use_module2=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
use_module1=1 use_module2=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
```

## synapse

```bash
ROOT_PATH=/data/Synapse/train_npz VOLUME_PATH=/data/Synapse/test_vol_h5 LIST_DIR=/data/Synapse/lists/lists_Synapse \
  IMG_SIZE=224 BATCH_SIZE=16 MAX_EPOCHS=300 BASE_LR=1e-4 SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=6 SYNAPSE_TOPK_DICE_THRESHOLD=84.10 \
  use_module1=1 use_module2=1 module1_width=16 module1_gain=0.1 module1_scale=1 \
  module2_width=8 module2_gain=0.25 module2_scale=1 \
  bash sh/run_seed_queue.sh synapse 2222 3407 5678

VOLUME_PATH=/data/Synapse/test_vol_h5 LIST_DIR=/data/Synapse/lists/lists_Synapse CKPT=/runs/path/to/single.pth bash sh/start_test_synapse.sh
```

## acdc

```bash
ROOT_PATH=/data/ACDC LIST_DIR=/data/ACDC/lists_ACDC \
  IMG_SIZE=224 BATCH_SIZE=12 MAX_EPOCHS=400 BASE_LR=1e-4 \
  use_module1=1 use_module2=1 module1_width=16 module1_gain=0.1 module1_scale=1 \
  module2_width=8 module2_gain=0.25 module2_scale=1 \
  bash sh/run_seed_queue.sh acdc 2222 3407 5678

ROOT_PATH=/data/ACDC LIST_DIR=/data/ACDC/lists_ACDC CKPT=/runs/path/to/single.pth bash sh/start_test_acdc.sh
```

## polyp

```bash
DATA_ROOT=/data/polyp/target DATASET_NAME=ClinicDB \
  IMG_SIZE=352 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=1e-4 \
  use_module1=1 use_module2=1 module1_width=16 module1_gain=0.1 module1_scale=1 \
  module2_width=8 module2_gain=0.25 module2_scale=1 \
  bash sh/run_seed_queue.sh polyp 2222 3407 5678

DATA_ROOT=/data/polyp/target SPLIT=test DATASET_NAME=ClinicDB CKPT=/runs/path/to/single.pth bash sh/start_test_polyp.sh
```

## isic

```bash
DATA_ROOT=/data/isic/target DATASET_NAME=ISIC2017 \
  IMG_SIZE=352 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=1e-4 \
  use_module1=1 use_module2=1 module1_width=16 module1_gain=0.1 module1_scale=1 \
  module2_width=8 module2_gain=0.25 module2_scale=1 \
  bash sh/run_seed_queue.sh isic 2222 3407 5678

DATA_ROOT=/data/isic/target SPLIT=test DATASET_NAME=ISIC2017 CKPT=/runs/path/to/single.pth bash sh/start_test_isic.sh
```

## busi

```bash
DATA_ROOT=/data/busi/target \
  IMG_SIZE=256 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=1e-4 \
  use_module1=1 use_module2=1 module1_width=16 module1_gain=0.1 module1_scale=1 \
  module2_width=8 module2_gain=0.25 module2_scale=1 \
  bash sh/run_seed_queue.sh busi 2222 3407 5678

DATA_ROOT=/data/busi/target SPLIT=test CKPT=/runs/path/to/single.pth bash sh/start_test_busi.sh
```

## cell

```bash
DATA_ROOT=/data/cell/target DATASET_NAME=DSB18 \
  IMG_SIZE=256 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=1e-4 \
  use_module1=1 use_module2=1 module1_width=16 module1_gain=0.1 module1_scale=1 \
  module2_width=8 module2_gain=0.25 module2_scale=1 \
  bash sh/run_seed_queue.sh cell 2222 3407 5678

DATA_ROOT=/data/cell/target SPLIT=test DATASET_NAME=DSB18 CKPT=/runs/path/to/single.pth bash sh/start_test_cell.sh
```

## 续训和后台队列

```bash
RESUME_FROM=/runs/path/to/resume_latest.pth use_module1=1 use_module2=1 \
  bash sh/run_seed_queue.sh acdc 2222 3407 5678

nohup env ROOT_PATH=/data/ACDC LIST_DIR=/data/ACDC/lists_ACDC \
  use_module1=1 use_module2=1 bash sh/run_seed_queue.sh acdc 2222 3407 5678 >/dev/null 2>&1 < /dev/null &
```

第一条命令依赖已导出的 ACDC 路径与原运行覆盖参数。单次测试应将 `CKPT` 指向推理权重并带同目录训练 `config.json`。正式运行通常保留 `USE_PRETRAIN=1` 并提供对应权重。若使用原始软件依赖，建议以 `python -s` 排查用户级 NumPy 覆盖，launcher 已有 `PYTHONNOUSERSITE=1`。
