# 261209 系列统一命令行参数覆盖

## 默认值依据及复现实验约束

全部 261209 研究分支采用相同基础参数接口和默认值，创新模块开关统一为 module1（分支名第一个模块）和 module2（第二个模块），默认均为 0；专属超参数名称仍按模块名称区分。Python 仅接受 --module1 和 --module2；训练配置仅记录这两个开关。本文优先采用 EMCAD CVPR 2024 正式论文 §4.1（https://openaccess.thecvf.com/content/CVPR2024/papers/Rahman_EMCAD_Efficient_Multi-scale_Convolutional_Attention_Decoding_for_Medical_Image_Segmentation_CVPR_2024_paper.pdf），并参考作者代码 https://github.com/SLDGroup/EMCAD。

| 数据集 | IMG_SIZE | BATCH_SIZE | MAX_EPOCHS | BASE_LR | WEIGHT_DECAY |
|---|---:|---:|---:|---:|---:|
| Synapse | 224 | 6 | 300 | 1e-4 | 1e-4 |
| ACDC | 224 | 12 | 400 | 1e-4 | 1e-4 |
| Polyp / ISIC | 352 | 16 | 200 | 1e-4 | 1e-4 |
| BUSI / DSB18 / EM | 256 | 16 | 200 | 1e-4 | 1e-4 |

默认 AdamW；PVTv2-B2、预训练开启、多尺度卷积核 1 3 5、并行深度卷积。Synapse/ACDC 为 CE 0.3 + Dice 0.7；二分类保留论文的 weighted BCE+IoU 和 paper 五项监督。Polyp/ISIC 多尺度比例 0.75 1.0 1.25，梯度裁剪 0.5；BUSI/Cell 固定输入尺寸。公开 train_polyp.py 的 argparse 默认 lr=5e-4、batch=8、mutation、cosine 与论文/本项目既有口径不同；本系列以论文披露数值优先，保留既有 constant 调度（论文未明确调度方式），不宣称逐行复刻公开脚本。ACDC 官方 README 指向 CASCADE，不宣称其 CASCADE 默认即 EMCAD 论文配置。

本次 Synapse Shell 默认 batch 16→6，直接 Python 原已是6；ACDC Python 默认 6/150→12/400，Shell 原已是12/400。原 261208_baseline 分支未修改，旧 baseline 默认 batch=16；若和既有 batch=16 实验公平比较，必须在全部模式和基线上统一显式 BATCH_SIZE=16（或统一使用6重跑）。Top-N、工程日志、路径、种子队列、预训练、网络结构和损失实现不变。仅 Shell 启动器负责运行时工程默认值，直接 Python 的部分非论文工程默认值可能不同。旧 max_iterations 不生效。



从项目根目录执行。显式环境变量优先于启动器默认值；不指定时沿用现有默认行为。训练队列位置参数指定种子。

```bash
mkdir -p logs
CONDA_BASE=/path/to/miniconda3 \
CONDA_ENV_PREFIX=/path/to/miniconda3/envs/sld_emcad \
CUDA_DEVICE=0 module1=1 module2=1 IMG_SIZE=224 BATCH_SIZE=6 MAX_EPOCHS=300 \
BASE_LR=1e-4 WEIGHT_DECAY=1e-4 NUM_WORKERS=8 \
CE_WEIGHT=0.3 DICE_WEIGHT=0.7 MODEL_TRACE=0 \
SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=6 \
SYNAPSE_TOPK_DICE_THRESHOLD=80 SAVE_LAST=1 \
nohup bash sh/run_seed_queue.sh synapse 2222 3407 5678 >"logs/bootstrap_$(date +%Y%m%d_%H%M%S)_$.log" 2>&1 </dev/null &
```

- 通用训练：CONDA_BASE, CONDA_ENV_PREFIX, PYTHON_BIN, CUDA_DEVICE, N_GPU, IMG_SIZE, BATCH_SIZE, MAX_EPOCHS, BASE_LR, WEIGHT_DECAY, NUM_WORKERS, VAL_NUM_WORKERS, PIN_MEMORY, DETERMINISTIC, MODEL_TRACE, ENCODER, USE_PRETRAIN, PRETRAINED_DIR, EXPANSION_FACTOR, KERNEL_SIZES（如 "1 3 5"）, LGAG_KS, ACTIVATION_MSCB, NO_DW_PARALLEL, CONCATENATION, SUPERVISION, ADAM_BETA1, ADAM_BETA2, ADAM_EPS, USE_AUGMENTATION, OUTPUT_DIR。
- Synapse/ACDC：CE_WEIGHT, DICE_WEIGHT, DICE_SMOOTH, ROT_FLIP_PROB, ROTATE_PROB, ROTATION_LIMIT, ROOT_PATH, LIST_DIR。
- Synapse：VOLUME_PATH, NUM_CLASSES, SYNAPSE_TOPK_ENABLED, SYNAPSE_TOPK_SIZE, SYNAPSE_TOPK_DICE_THRESHOLD, SAVE_LAST。Z_SPACING 是导出间距相关设置，不改变体素网格距离指标。旧 --max_iterations 不控制实际训练终止，实际迭代数由 MAX_EPOCHS 和批次数计算。
- ACDC：VALIDATE_EVERY, INFERENCE_BATCH_SIZE, MAX_TRAIN_BATCHES, MAX_VALID_VOLUMES, AMP, CHECKPOINT, DEVICE。
- Polyp/ISIC/BUSI/Cell：DATA_ROOT, DATASET_NAME, VAL_BATCH_SIZE, CLIP, SCHEDULER, MIN_LR, COSINE_T_MAX（仅 cosine，默认 MAX_EPOCHS）, SCALE_RATES（空格分隔）, USE_MULTI_SCALE_TRAINING, VALIDATE_EVERY, MAX_TRAIN_BATCHES, MAX_VALID_CASES, AMP, CHECKPOINT, DEVICE, THRESHOLD, STRUCTURE_KERNEL_SIZE, STRUCTURE_BOUNDARY_WEIGHT, STRUCTURE_IOU_SMOOTH, STRUCTURE_BCE_WEIGHT, STRUCTURE_IOU_WEIGHT, AUG_ROTATION_LIMIT, AUG_ROTATE_PROB, AUG_VERTICAL_FLIP_PROB, AUG_HORIZONTAL_FLIP_PROB。Polyp/Cell 另支持 INPUT_CHANNELS, MERGE_INSTANCE_MASKS；ISIC/BUSI 保持 RGB。
- PIN_MEMORY：Synapse 默认 1；其他训练默认 CUDA 时开启，显式 0/1 覆盖。
- 队列：CONTINUE_ON_ERROR, RUN_PURPOSE；单次启动使用 SEED。
- 测试参数：CUDA_DEVICE, CKPT, MODEL_TRACE, SEED, DETERMINISTIC, NUM_WORKERS；Synapse 另有 TRAIN_CONFIG, VOLUME_PATH, LIST_DIR, SAVE_PNG, SAVE_VOLUMES, Z_SPACING；ACDC 另有 ROOT_PATH, LIST_DIR, INFERENCE_BATCH_SIZE, MAX_CASES, Z_SPACING, DEVICE, SAVE_NII, SAVE_NPZ；二分类另有 DATASET_NAME, SPLIT, DATA_ROOT, INFERENCE_BATCH_SIZE, THRESHOLD, MAX_CASES, DEVICE, SAVE_PROBABILITIES, SAVE_PREDICTIONS。

测试按 checkpoint 的 config.json 恢复模型结构；不要对已有权重任意更改结构。固定数据划分和网络前向实现不变。所有训练入口默认保持 AdamW 和既有学习率设置；显式 OPTIMIZER=adam/sgd 或 SCHEDULER=cosine 才选择其他优化策略。

- OPTIMIZER=adamw（默认）/adam/sgd；MOMENTUM=0.9、NESTEROV=0 仅用于 SGD；ADAM_AMSGRAD=0 仅用于 Adam/AdamW。ADAM_BETA1、ADAM_BETA2、ADAM_EPS 同样仅用于 Adam/AdamW。
- SCHEDULER=constant（默认）/cosine；MIN_LR=1e-6，COSINE_T_MAX 默认 MAX_EPOCHS；cosine 以 epoch 为单位更新。
