#!/usr/bin/env bash
# 使用Bash严格模式；任一未处理错误、未定义变量或失败管道都会终止启动，避免后台任务带错参数运行。
set -euo pipefail

# 1 records the first actual forward pass in each phase; 0 disables layer tracing.
export MODEL_TRACE="${MODEL_TRACE:-1}"



#通过 CUDA_DEVICE 指定暴露的物理显卡，未指定时默认使用0号卡。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"



# 本次实验要验证的目的；Cell 启动器会复用这里的日志逻辑。
RUN_PURPOSE="${RUN_PURPOSE:-原始 EMCAD 基线 Polyp 数据集验证}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"


cd "${PROJECT_DIR}"


#205
#CONDA_BASE="/home/elham/anaconda3"
#CONDA_ENV_PREFIX="/home/mlf/anaconda3/envs/sld_emcad"

#209服务器
#CONDA_BASE="${CONDA_BASE:-/home/mlf/anaconda3}"
#CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/home/mlf/anaconda3/envs/sld_emcad}"


#210服务器
CONDA_BASE="${CONDA_BASE:-/home/lzq/lzqEnvs/miniconda3}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${CONDA_BASE}/envs/sld_emcad}"


#autoDL
#CONDA_BASE="${CONDA_BASE:-/root/miniconda3}"
#CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/root/miniconda3/envs/sld_emcad}"




source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_PREFIX}"
export PYTHONNOUSERSITE=1


PYTHON_BIN="${PYTHON_BIN:-python}"

N_GPU="${N_GPU:-1}"

export PYTHONUNBUFFERED=1

# DATASET用于日志分类，DATASET_NAME选择target目录下的具体息肉数据集，默认ClinicDB。
DATASET="${DATASET:-Polyp}"
DATASET_NAME="${DATASET_NAME:-ClinicDB}"


# DATASET同时决定默认输出父目录，只允许用作单层目录名的字符。
[[ "${DATASET}" =~ ^[A-Za-z0-9._-]+$ ]] || {
  echo "[ERROR] invalid DATASET output label: ${DATASET}"
  exit 1
}

# 训练尺寸、训练/验证批量、epoch、AdamW学习率/权重衰减和梯度值裁剪均可由环境变量覆盖。
IMG_SIZE="${IMG_SIZE:-352}"
BATCH_SIZE="${BATCH_SIZE:-16}"


VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-16}"
MAX_EPOCHS="${MAX_EPOCHS:-200}"
BASE_LR="${BASE_LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
#在训练脚本里通常指**梯度裁剪阈值 gradient clipping 它通常用于限制反向传播时的梯度大小，防止梯度爆炸。CLIP=0.5 表示：把模型所有参数梯度的总范数限制在不超过 `0.5`。
#梯度裁剪主要用于：
# - 防止梯度爆炸；
# - 稳定训练过程；
# - 减少loss突然飙升；
# - 在 RNN、Transformer、医学图像分割等容易出现梯度波动的任务中常用。
# 在医学图像分割里，比如多数据集训练、难样本较多、loss 权重较大时，CLIP=0.5可以避免某一批难样本把参数更新幅度拉得过大。
#总计：CLIP=0.5 通常决定的是：反向传播后，模型梯度允许的最大更新幅度上限。它主要用来稳定训练、防止梯度爆炸；值越小更新越保守，值越大更新越激进。
CLIP="${CLIP:-0.5}"
SCHEDULER="${SCHEDULER:-constant}"

NUM_WORKERS="${NUM_WORKERS:-8}"
SCALE_RATES="${SCALE_RATES:-0.75 1.0 1.25}"
read -r -a SCALE_RATES_ARRAY <<< "${SCALE_RATES}"
(( ${#SCALE_RATES_ARRAY[@]} > 0 )) || { echo "[ERROR] SCALE_RATES must not be empty" >&2; exit 2; }
SCALE_RATES_DISPLAY="${SCALE_RATES_ARRAY[*]}"
KERNEL_SIZES="${KERNEL_SIZES:-1 3 5}"
read -r -a KERNEL_SIZES_ARRAY <<< "${KERNEL_SIZES}"
(( ${#KERNEL_SIZES_ARRAY[@]} > 0 )) || { echo "[ERROR] KERNEL_SIZES must not be empty" >&2; exit 2; }
KERNEL_SIZES_DISPLAY="${KERNEL_SIZES_ARRAY[*]}"

DETERMINISTIC="${DETERMINISTIC:-1}"
SEED="${SEED:-2222}"
#每隔多少个 epoch 做一次验证。1 表示每个 epoch 都验证，并用于更新 best.pth
VALIDATE_EVERY="${VALIDATE_EVERY:-1}"
# 中间 epoch_N.pth 保存已停用；保留原配置便于审核。
#每个 epoch 最多训练多少个 batch。0 表示不限制；大于 0 通常用于快速调试或冒烟测试。
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
#每次验证最多评估多少个病例。0 表示使用完整验证集；大于 0 会截断验证集，不适合正式实验。
MAX_VALID_CASES="${MAX_VALID_CASES:-0}"
#运算设备。auto 时由 Python 自动选择 CUDA 或 CPU；也可以写 cuda、cuda:0 或 cpu。属于硬件运行选项，论文可能报告 GPU 型号，但不会把 DEVICE=auto 当作模型超参数。
#DEVICE="${DEVICE:-auto}"
DEVICE="${DEVICE:-cuda}"

# EMCAD结构参数：编码器、MSCB扩张率、LGAG核、激活和二分类监督策略。
# supervision=paper对应四个单头损失加四头logits求和后的第五项损失。
ENCODER="${ENCODER:-pvt_v2_b2}"
EXPANSION_FACTOR="${EXPANSION_FACTOR:-2}"
LGAG_KS="${LGAG_KS:-3}"
ACTIVATION_MSCB="${ACTIVATION_MSCB:-relu6}"

#二分类任务，深监督方式是paper
SUPERVISION="${SUPERVISION:-paper}"


#这是多尺度训练总开关。
USE_MULTI_SCALE_TRAINING="${USE_MULTI_SCALE_TRAINING:-1}"


#####################################################################

INPUT_CHANNELS="${INPUT_CHANNELS:-3}"
MERGE_INSTANCE_MASKS="${MERGE_INSTANCE_MASKS:-0}"


case "${USE_MULTI_SCALE_TRAINING}" in
  0|1) ;;
  *) echo "[ERROR] USE_MULTI_SCALE_TRAINING must be 0 or 1"; exit 1 ;;
esac
case "${INPUT_CHANNELS}" in
  1|3) ;;
  *) echo "[ERROR] INPUT_CHANNELS must be 1 or 3"; exit 1 ;;
esac
case "${MERGE_INSTANCE_MASKS}" in
  0|1) ;;
  *) echo "[ERROR] MERGE_INSTANCE_MASKS must be 0 or 1"; exit 1 ;;
esac
MULTI_SCALE_ARGS=()
if [[ "${USE_MULTI_SCALE_TRAINING}" == "0" ]]; then MULTI_SCALE_ARGS+=(--no_multi_scale); fi
IMAGE_MODE_ARGS=()
if [[ "${INPUT_CHANNELS}" == "1" ]]; then IMAGE_MODE_ARGS+=(--grayscale); fi

# 数据根目录应包含 <dataset>/{train,val}/{images,masks}；默认输出按 DATASET 隔离并可外部覆盖。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/polyp/target}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/model_pth/${DATASET}}"
PRETRAINED_DIR="${PRETRAINED_DIR:-${PROJECT_DIR}/../../../../pretrained_pth/pvt}"

# 白名单正则只允许安全文件名字符，防止DATASET_NAME把路径拼接到意外目录；失败退出码为1。
[[ "${DATASET_NAME}" =~ ^[A-Za-z0-9._-]+$ ]] || {
  echo "[ERROR] invalid DATASET_NAME: ${DATASET_NAME}"
  exit 1
}

# 四个test块分别确认训练和验证图像/掩膜目录存在；任一缺失都以退出码1停止。
test -d "${DATA_ROOT}/${DATASET_NAME}/train/images" || {
  echo "[ERROR] train images not found"
  exit 1
}

test -d "${DATA_ROOT}/${DATASET_NAME}/train/masks" || {
  echo "[ERROR] train masks not found"
  exit 1
}

test -d "${DATA_ROOT}/${DATASET_NAME}/val/images" || {
  echo "[ERROR] val images not found"
  exit 1
}

test -d "${DATA_ROOT}/${DATASET_NAME}/val/masks" || {
  echo "[ERROR] val masks not found"
  exit 1
}

# PVTv2编码器需要与名称对应的本地预训练权重；ResNet等其他编码器跳过此文件检查。
USE_PRETRAIN="${USE_PRETRAIN:-1}"
[[ "${USE_PRETRAIN}" =~ ^[01]$ ]] || { echo "[ERROR] USE_PRETRAIN must be 0 or 1" >&2; exit 2; }
if [[ -z "${RESUME_FROM:-}" && "${USE_PRETRAIN}" == 1 && "${ENCODER}" == pvt_v2_* ]]; then
  test -f "${PRETRAINED_DIR}/${ENCODER}.pth" || {
    echo "[ERROR] pretrained model not found:"
    echo "${PRETRAINED_DIR}/${ENCODER}.pth"
    exit 1
  }
fi


# 时间戳和12位随机十六进制共同保证并发运行标识不重复。
TS="$(date +%F_%H%M%S)"
RAND="$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"

RUN_ID="train_${DATASET}_${DATASET_NAME}_${TS}_gpu${CUDA_VISIBLE_DEVICES}_SEED${SEED}_RAND${RAND}"

# 参数快照追加到日志；终端只保留便于复制的RUN_ID和后续PID/路径信息。
source "${PROJECT_DIR}/sh/ddxx_options.sh"
ddxx_options train
test -f "${PROJECT_DIR}/train_polyp.py" || { echo "[ERROR] Missing Python entry" >&2; exit 2; }
"${PYTHON_BIN}" -m lib.ddxx_options "${DDXX_ARGS[@]}"
RUN_DIR="$("${PYTHON_BIN}" -m lib.experiment_paths \
  "${DDXX_OUTPUT_DIR}" "${DATASET}" "${DATASET_NAME}" "${ENCODER}" "${IMG_SIZE}" \
  "${BATCH_SIZE}" "${MAX_EPOCHS}" "${SUPERVISION}" "${BASE_LR}" "${EXPANSION_FACTOR}" \
  "${LGAG_KS}" "${ACTIVATION_MSCB}" "${SEED}" "${KERNEL_SIZES_ARRAY[@]}")"
# 与261114_topN_nrgz_mjzsy_CEPA一致：完整训练日志集中在项目根目录logs下。
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_${DATASET}_${DATASET_NAME}__imgSize${IMG_SIZE}_batchSize${BATCH_SIZE}_lr${BASE_LR}_epo${MAX_EPOCHS}_${TS}_RAND_${RAND}.log"
PID_FILE="${RUN_DIR}/${RUN_ID}.pid"

# Optional command-line overrides; unchanged defaults retain the existing behavior.
EXTRA_ARGS=()
# Complete epoch-boundary checkpoints (distinct from CHECKPOINT warm start).
RESUME_ENABLED="${RESUME_ENABLED:-1}"
[[ "${RESUME_ENABLED}" =~ ^[01]$ ]] || { echo "[ERROR] RESUME_ENABLED must be 0 or 1" >&2; exit 2; }
if [[ "${RESUME_ENABLED}" == 0 && -n "${RESUME_FROM:-}" ]]; then
  echo "[ERROR] RESUME_FROM requires RESUME_ENABLED=1" >&2; exit 2
fi
EXTRA_ARGS+=(--resume_enabled "${RESUME_ENABLED}")
RESUME_SAVE_EVERY="${RESUME_SAVE_EVERY:-}"
RESUME_FROM="${RESUME_FROM:-}"
if [[ -n "${RESUME_SAVE_EVERY}" && ! "${RESUME_SAVE_EVERY}" =~ ^[1-9][0-9]*$ ]]; then
  echo "[ERROR] RESUME_SAVE_EVERY must be a positive integer" >&2; exit 2
fi
if [[ -n "${RESUME_FROM}" && ! -f "${RESUME_FROM}" ]]; then
  echo "[ERROR] resume checkpoint not found: ${RESUME_FROM}" >&2; exit 2
fi
if [[ -n "${RESUME_SAVE_EVERY}" ]]; then EXTRA_ARGS+=(--resume_save_every "${RESUME_SAVE_EVERY}"); fi
if [[ -n "${RESUME_FROM}" ]]; then EXTRA_ARGS+=(--resume_from "${RESUME_FROM}"); fi
USE_PRETRAIN="${USE_PRETRAIN:-1}"
case "${USE_PRETRAIN}" in
  0|1) [[ "${USE_PRETRAIN}" != "0" ]] || EXTRA_ARGS+=(--no_pretrain) ;;
  *) echo "[ERROR] USE_PRETRAIN must be 0 or 1" >&2; exit 2 ;;
esac
NO_DW_PARALLEL="${NO_DW_PARALLEL:-0}"
case "${NO_DW_PARALLEL}" in
  0|1) [[ "${NO_DW_PARALLEL}" != "1" ]] || EXTRA_ARGS+=(--no_dw_parallel) ;;
  *) echo "[ERROR] NO_DW_PARALLEL must be 0 or 1" >&2; exit 2 ;;
esac
CONCATENATION="${CONCATENATION:-0}"
case "${CONCATENATION}" in
  0|1) [[ "${CONCATENATION}" != "1" ]] || EXTRA_ARGS+=(--concatenation) ;;
  *) echo "[ERROR] CONCATENATION must be 0 or 1" >&2; exit 2 ;;
esac
AMP="${AMP:-0}"
case "${AMP}" in
  0|1) [[ "${AMP}" != "1" ]] || EXTRA_ARGS+=(--amp) ;;
  *) echo "[ERROR] AMP must be 0 or 1" >&2; exit 2 ;;
esac
CHECKPOINT="${CHECKPOINT:-}"
if [[ -n "${CHECKPOINT}" ]]; then EXTRA_ARGS+=(--checkpoint "${CHECKPOINT}"); fi
USE_AUGMENTATION="${USE_AUGMENTATION:-1}"
case "${USE_AUGMENTATION}" in
  0|1) [[ "${USE_AUGMENTATION}" != "0" ]] || EXTRA_ARGS+=(--no_augmentation) ;;
  *) echo "[ERROR] USE_AUGMENTATION must be 0 or 1" >&2; exit 2 ;;
esac
MIN_LR="${MIN_LR:-1e-6}"
EXTRA_ARGS+=(--min_lr "${MIN_LR}")
THRESHOLD="${THRESHOLD:-0.5}"
EXTRA_ARGS+=(--threshold "${THRESHOLD}")

ADAM_BETA1="${ADAM_BETA1:-0.9}"
EXTRA_ARGS+=(--adam_beta1 "${ADAM_BETA1}")
ADAM_BETA2="${ADAM_BETA2:-0.999}"
EXTRA_ARGS+=(--adam_beta2 "${ADAM_BETA2}")
ADAM_EPS="${ADAM_EPS:-1e-8}"
EXTRA_ARGS+=(--adam_eps "${ADAM_EPS}")
STRUCTURE_KERNEL_SIZE="${STRUCTURE_KERNEL_SIZE:-31}"
EXTRA_ARGS+=(--structure_kernel_size "${STRUCTURE_KERNEL_SIZE}")
STRUCTURE_BOUNDARY_WEIGHT="${STRUCTURE_BOUNDARY_WEIGHT:-5.0}"
EXTRA_ARGS+=(--structure_boundary_weight "${STRUCTURE_BOUNDARY_WEIGHT}")
STRUCTURE_IOU_SMOOTH="${STRUCTURE_IOU_SMOOTH:-1.0}"
EXTRA_ARGS+=(--structure_iou_smooth "${STRUCTURE_IOU_SMOOTH}")
STRUCTURE_BCE_WEIGHT="${STRUCTURE_BCE_WEIGHT:-1.0}"
EXTRA_ARGS+=(--structure_bce_weight "${STRUCTURE_BCE_WEIGHT}")
STRUCTURE_IOU_WEIGHT="${STRUCTURE_IOU_WEIGHT:-1.0}"
EXTRA_ARGS+=(--structure_iou_weight "${STRUCTURE_IOU_WEIGHT}")

AUG_ROTATION_LIMIT="${AUG_ROTATION_LIMIT:-90}"
EXTRA_ARGS+=(--aug_rotation_limit "${AUG_ROTATION_LIMIT}")
AUG_ROTATE_PROB="${AUG_ROTATE_PROB:-0.5}"
EXTRA_ARGS+=(--aug_rotate_prob "${AUG_ROTATE_PROB}")
AUG_VERTICAL_FLIP_PROB="${AUG_VERTICAL_FLIP_PROB:-0.5}"
EXTRA_ARGS+=(--aug_vertical_flip_prob "${AUG_VERTICAL_FLIP_PROB}")
AUG_HORIZONTAL_FLIP_PROB="${AUG_HORIZONTAL_FLIP_PROB:-0.5}"
EXTRA_ARGS+=(--aug_horizontal_flip_prob "${AUG_HORIZONTAL_FLIP_PROB}")

VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-}"
if [[ -n "${VAL_NUM_WORKERS}" ]]; then EXTRA_ARGS+=(--val_num_workers "${VAL_NUM_WORKERS}"); fi

PIN_MEMORY="${PIN_MEMORY:-}"
if [[ -n "${PIN_MEMORY}" ]]; then EXTRA_ARGS+=(--pin_memory "${PIN_MEMORY}"); fi
COSINE_T_MAX="${COSINE_T_MAX:-}"
if [[ -n "${COSINE_T_MAX}" ]]; then EXTRA_ARGS+=(--cosine_t_max "${COSINE_T_MAX}"); fi

OPTIMIZER="${OPTIMIZER:-adamw}"
MOMENTUM="${MOMENTUM:-0.9}"
NESTEROV="${NESTEROV:-0}"
ADAM_AMSGRAD="${ADAM_AMSGRAD:-0}"
EXTRA_ARGS+=(--optimizer "${OPTIMIZER}" --momentum "${MOMENTUM}" --nesterov "${NESTEROV}" --adam_amsgrad "${ADAM_AMSGRAD}")

PARAM_NAMES=(
  DDXX_MODE DDXX_CONFIG
  RESUME_ENABLED RESUME_SAVE_EVERY RESUME_FROM
  OPTIMIZER MOMENTUM NESTEROV ADAM_AMSGRAD
  PIN_MEMORY COSINE_T_MAX
  VAL_NUM_WORKERS
  AUG_ROTATION_LIMIT AUG_ROTATE_PROB AUG_VERTICAL_FLIP_PROB AUG_HORIZONTAL_FLIP_PROB
  ADAM_BETA1 ADAM_BETA2 ADAM_EPS STRUCTURE_KERNEL_SIZE STRUCTURE_BOUNDARY_WEIGHT STRUCTURE_IOU_SMOOTH STRUCTURE_BCE_WEIGHT STRUCTURE_IOU_WEIGHT
  USE_PRETRAIN NO_DW_PARALLEL CONCATENATION AMP CHECKPOINT USE_AUGMENTATION MIN_LR THRESHOLD

  MODEL_TRACE
  CONDA_BASE CONDA_ENV_PREFIX PYTHON_BIN PYTHONNOUSERSITE
  PROJECT_DIR CUDA_VISIBLE_DEVICES
  DATASET TS RAND RUN_ID RUN_DIR
  LOG_DIR LOG_FILE PID_FILE DATASET_NAME DATA_ROOT OUTPUT_DIR
  IMG_SIZE BATCH_SIZE VAL_BATCH_SIZE MAX_EPOCHS BASE_LR
  WEIGHT_DECAY NUM_WORKERS SEED USE_MULTI_SCALE_TRAINING INPUT_CHANNELS
  MERGE_INSTANCE_MASKS SCHEDULER N_GPU RUN_PURPOSE KERNEL_SIZES_DISPLAY
  SCALE_RATES_DISPLAY ENCODER EXPANSION_FACTOR LGAG_KS ACTIVATION_MSCB
  SUPERVISION PRETRAINED_DIR CLIP DETERMINISTIC VALIDATE_EVERY
  MAX_TRAIN_BATCHES MAX_VALID_CASES DEVICE
)
{
  echo "[INFO] parameters:"
  for name in "${PARAM_NAMES[@]}"; do printf '[INFO] %-24s=%s\n' "$name" "${!name}"; done
  echo "---------------------------ready to train---------------------------------"
} | tee -a "${LOG_FILE}"


# 单个多行命令块：nohup忽略挂断，env注入RUN_ID供stop脚本从/proc校验，python -u关闭解释器输出缓冲。
# 参数固定使用[1,3,5]并行尺度、constant调度和0.75/1/1.25多尺度训练；末尾重定向日志、断开stdin并放入后台。
nohup env RUN_ID="${RUN_ID}" "${PYTHON_BIN}" -u train_polyp.py \
  --data_root "${DATA_ROOT}" \
  --dataset_name "${DATASET_NAME}" \
  --output_dir "${OUTPUT_DIR}" \
  --run_dir "${RUN_DIR}" \
  --run_name "${RUN_ID}" \
  --encoder "${ENCODER}" \
  --kernel_sizes "${KERNEL_SIZES_ARRAY[@]}" \
  --expansion_factor "${EXPANSION_FACTOR}" \
  --lgag_ks "${LGAG_KS}" \
  --activation_mscb "${ACTIVATION_MSCB}" \
  --supervision "${SUPERVISION}" \
  --merge_instance_masks "${MERGE_INSTANCE_MASKS}" \
  --pretrained_dir "${PRETRAINED_DIR}" \
  --img_size "${IMG_SIZE}" \
  --batch_size "${BATCH_SIZE}" \
  --val_batch_size "${VAL_BATCH_SIZE}" \
  --max_epochs "${MAX_EPOCHS}" \
  --base_lr "${BASE_LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --clip "${CLIP}" \
  --scheduler "${SCHEDULER}" \
  --scale_rates "${SCALE_RATES_ARRAY[@]}" \
  "${MULTI_SCALE_ARGS[@]}" \
  "${IMAGE_MODE_ARGS[@]}" \
  --n_gpu "${N_GPU}" \
  --num_workers "${NUM_WORKERS}" \
  --seed "${SEED}" \
  --deterministic "${DETERMINISTIC}" \
  --validate_every "${VALIDATE_EVERY}" \
  --max_train_batches "${MAX_TRAIN_BATCHES}" \
  --max_valid_cases "${MAX_VALID_CASES}" \
  --device "${DEVICE}" \
  "${DDXX_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &

# $!取得最近后台进程PID；写入PID文件后，stop_train_polyp.sh会同时校验PID和RUN_ID再停止。
PID=$!

echo "[INFO] PID=${PID}"
echo "${PID}" > "${PID_FILE}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] RUN_OUTPUT=${RUN_DIR}"
