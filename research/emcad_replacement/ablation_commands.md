# 统一启动命令

在研究分支的仓库根目录执行。下面的路径和参数均可换成训练机的实际值。二分类系列用同一数据集环境变量区分子类型，Synapse 启用原 Top-N 可显式设置 `SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=5`。

## 四格消融

```bash
export CONDA_BASE=/path/to/miniconda3 CONDA_ENV_PREFIX=/path/to/sld_emcad
export CUDA_DEVICE=0 ENCODER=pvt_v2_b2 PRETRAINED_DIR=/path/to/pvt
export ROOT_PATH=/path/to/Synapse/train_npz VOLUME_PATH=/path/to/Synapse/test_vol_h5
export LIST_DIR=/path/to/Synapse/lists/lists_Synapse
export IMG_SIZE=224 BATCH_SIZE=16 MAX_EPOCHS=300 BASE_LR=0.0001
export SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=5
use_module1=0 use_module2=0 bash sh/run_seed_queue.sh synapse 2222 3407 5678
use_module1=1 use_module2=0 module1_strength=0.8 bash sh/run_seed_queue.sh synapse 2222 3407 5678
use_module1=0 use_module2=1 module2_temperature=0.9 module2_window=3 bash sh/run_seed_queue.sh synapse 2222 3407 5678
use_module1=1 use_module2=1 module1_strength=0.8 module2_temperature=0.9 module2_window=3 bash sh/run_seed_queue.sh synapse 2222 3407 5678
CKPT=/path/to/experiment/selected_topk_checkpoint.pth WAIT_FOR_RESULT=1 bash sh/start_test_synapse.sh
```

Synapse 的权重名由原选模器生成。使用 `synapse_topk_manifest.json` 中的实际权重路径，或预先设置 `SAVE_LAST=1` 以获得最终轮权重。

以下命令从独立 shell 设置各系列的数据路径和参数，避免复用上一实验 export 的输入、轮数或列表。启动同一系列的四格时替换两个开关并保持核心参数一致。续训请只向队列传对应 checkpoint 的那个 seed。

## ACDC

```bash
ROOT_PATH=/data/ACDC LIST_DIR=/data/ACDC/lists_ACDC IMG_SIZE=224 BATCH_SIZE=12 MAX_EPOCHS=400 BASE_LR=0.0001 use_module1=1 use_module2=1 bash sh/run_seed_queue.sh acdc 2222 3407 5678
ROOT_PATH=/data/ACDC LIST_DIR=/data/ACDC/lists_ACDC CKPT=/path/to/best.pth INFERENCE_BATCH_SIZE=4 WAIT_FOR_RESULT=1 bash sh/start_test_acdc.sh
```

列表沿用基线的 `train.txt`、`valid.txt` 和 `test.txt`。

## Polyp

```bash
DATA_ROOT=/data/polyp/target DATASET_NAME=ClinicDB IMG_SIZE=352 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=0.0001 use_module1=1 use_module2=1 bash sh/run_seed_queue.sh polyp 2222 3407 5678
DATA_ROOT=/data/polyp/target DATASET_NAME=ClinicDB CKPT=/path/to/best.pth SPLIT=test INFERENCE_BATCH_SIZE=1 WAIT_FOR_RESULT=1 bash sh/start_test_polyp.sh
```

`DATASET_NAME` 单独切换 `ClinicDB`、`ColonDB`、`ETIS`、`Kvasir`、`BKAI`。根目录包含 `<DATASET_NAME>/{train,val,test}/{images,masks}`。

## BUSI

```bash
DATA_ROOT=/data/busi/target IMG_SIZE=256 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=0.0001 use_module1=1 use_module2=1 bash sh/run_seed_queue.sh busi 2222 3407 5678
DATA_ROOT=/data/busi/target CKPT=/path/to/best.pth SPLIT=test INFERENCE_BATCH_SIZE=1 WAIT_FOR_RESULT=1 bash sh/start_test_busi.sh
```

按原 `prepare_busi_splits.py` 输出目录与划分摘要提供数据。

## ISIC

```bash
DATA_ROOT=/data/isic/target DATASET_NAME=ISIC2018 IMG_SIZE=352 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=0.0001 use_module1=1 use_module2=1 bash sh/run_seed_queue.sh isic 2222 3407 5678
DATA_ROOT=/data/isic/target DATASET_NAME=ISIC2018 CKPT=/path/to/best.pth SPLIT=test INFERENCE_BATCH_SIZE=1 WAIT_FOR_RESULT=1 bash sh/start_test_isic.sh
```

`DATASET_NAME` 单独切换 `ISIC2017` 或 `ISIC2018`。按原 `prepare_isic_splits.py` 准备子目录和 `split_manifest.csv`、`split_summary.json`。

## Cell

```bash
DATA_ROOT=/data/cell/target DATASET_NAME=DSB18 IMG_SIZE=256 BATCH_SIZE=16 MAX_EPOCHS=200 BASE_LR=0.0001 use_module1=1 use_module2=1 bash sh/run_seed_queue.sh cell 2222 3407 5678
DATA_ROOT=/data/cell/target DATASET_NAME=DSB18 CKPT=/path/to/best.pth SPLIT=test INFERENCE_BATCH_SIZE=1 WAIT_FOR_RESULT=1 bash sh/start_test_cell.sh
```

`DATASET_NAME` 单独切换 `DSB18` 或 `EM`。所选子目录需沿用原 `{train,val,test}/{images,masks}` 布局。
