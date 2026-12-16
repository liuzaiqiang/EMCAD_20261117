#!/usr/bin/env bash
# Bash严格模式让路径检查、环境激活或后台命令准备失败时立即退出。
set -euo pipefail

# 1 records the first actual forward pass in each phase; 0 disables layer tracing.
export MODEL_TRACE="${MODEL_TRACE:-0}"





# 本次实验要验证的目的；也可在启动命令前用 RUN_PURPOSE=... 覆盖。
RUN_PURPOSE="${RUN_PURPOSE:-未填写（请设置 RUN_PURPOSE）}"

# 固定项目根和工作目录，避免调用者所在目录影响相对路径。
#PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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


# 限定GPU并关闭Python标准流缓冲，便于实时观察nohup日志。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
N_GPU="${N_GPU:-1}"
export PYTHONUNBUFFERED=1

# DATASET_NAME只允许ISIC2017或ISIC2018，默认训练ISIC2018。
DATASET="ISIC"
DATASET_NAME="${DATASET_NAME:-ISIC2018}"

# 二分类训练、验证、优化、阈值与学习率调度参数；外部同名环境变量优先。
IMG_SIZE="${IMG_SIZE:-352}"
BATCH_SIZE="${BATCH_SIZE:-16}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-16}"
MAX_EPOCHS="${MAX_EPOCHS:-200}"
BASE_LR="${BASE_LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
CLIP="${CLIP:-0.5}"
THRESHOLD="${THRESHOLD:-0.5}"
SCHEDULER="${SCHEDULER:-constant}"
MIN_LR="${MIN_LR:-1e-6}"

# 数据加载、可复现性、保存/验证频率和调试上限；0上限表示由Python处理为不限制。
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
VALIDATE_EVERY="${VALIDATE_EVERY:-1}"
# 中间 epoch_N.pth 保存已停用；保留原配置便于审核。
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
MAX_VALID_CASES="${MAX_VALID_CASES:-0}"
DEVICE="${DEVICE:-cuda}"

# EMCAD编码器和解码器关键结构参数；paper监督用于二分类论文五项损失。
ENCODER="${ENCODER:-pvt_v2_b2}"
EXPANSION_FACTOR="${EXPANSION_FACTOR:-2}"
LGAG_KS="${LGAG_KS:-3}"
ACTIVATION_MSCB="${ACTIVATION_MSCB:-relu6}"
SUPERVISION="${SUPERVISION:-paper}"


# prepared数据、模型输出与PVT预训练权重目录。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/isic/target}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/model_pth/ISIC}"
PRETRAINED_DIR="${PRETRAINED_DIR:-${PROJECT_DIR}/../../../../pretrained_pth/pvt}"

# case白名单验证数据集名称；不匹配时打印原因并以退出码1结束。
case "${DATASET_NAME}" in
  ISIC2017|ISIC2018)
    ;;
  *)
    echo "[ERROR] DATASET_NAME must be ISIC2017 or ISIC2018"
    exit 1
    ;;
esac

# 依次检查训练/验证图像与掩膜、固定划分清单和划分摘要，防止缺文件时才在Python深处失败。
test -d "${DATA_ROOT}/${DATASET_NAME}/train/images" || {
  echo "[ERROR] train images not found:"
  echo "${DATA_ROOT}/${DATASET_NAME}/train/images"
  exit 1
}

test -d "${DATA_ROOT}/${DATASET_NAME}/train/masks" || {
  echo "[ERROR] train masks not found:"
  echo "${DATA_ROOT}/${DATASET_NAME}/train/masks"
  exit 1
}

test -d "${DATA_ROOT}/${DATASET_NAME}/val/images" || {
  echo "[ERROR] val images not found:"
  echo "${DATA_ROOT}/${DATASET_NAME}/val/images"
  exit 1
}

test -d "${DATA_ROOT}/${DATASET_NAME}/val/masks" || {
  echo "[ERROR] val masks not found:"
  echo "${DATA_ROOT}/${DATASET_NAME}/val/masks"
  exit 1
}

test -f "${DATA_ROOT}/${DATASET_NAME}/split_manifest.csv" || {
  echo "[ERROR] split_manifest.csv not found"
  exit 1
}

test -f "${DATA_ROOT}/${DATASET_NAME}/split_summary.json" || {
  echo "[ERROR] split_summary.json not found"
  exit 1
}

# 仅PVTv2编码器要求本地同名预训练权重文件。
USE_PRETRAIN="${USE_PRETRAIN:-1}"
[[ "${USE_PRETRAIN}" =~ ^[01]$ ]] || { echo "[ERROR] USE_PRETRAIN must be 0 or 1" >&2; exit 2; }
if [[ -z "${RESUME_FROM:-}" && "${USE_PRETRAIN}" == 1 && "${ENCODER}" == pvt_v2_* ]]; then
  test -f "${PRETRAINED_DIR}/${ENCODER}.pth" || {
    echo "[ERROR] pretrained model not found:"
    echo "${PRETRAINED_DIR}/${ENCODER}.pth"
    exit 1
  }
fi

# 输出根目录由shell创建，Python再建立本次RUN_ID子目录。

# 秒级时间戳和随机后缀生成唯一RUN_ID。
TS="$(date +%F_%H%M%S)"
RAND="$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"

# 训练日志集中在项目根logs；PID与训练产物仍在实验目录。
RUN_ID="train_${DATASET}_${DATASET_NAME}_${TS}_gpu${CUDA_VISIBLE_DEVICES}_SEED${SEED}_RAND${RAND}"

# 把关键配置追加进日志，终端单独打印RUN_ID供停止脚本使用。
source "${PROJECT_DIR}/sh/ddxx_options.sh"
ddxx_options train
test -f "${PROJECT_DIR}/train_isic.py" || { echo "[ERROR] Missing Python entry" >&2; exit 2; }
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
USE_MULTI_SCALE_TRAINING="${USE_MULTI_SCALE_TRAINING:-1}"
case "${USE_MULTI_SCALE_TRAINING}" in
  0|1) [[ "${USE_MULTI_SCALE_TRAINING}" != "0" ]] || EXTRA_ARGS+=(--no_multi_scale) ;;
  *) echo "[ERROR] USE_MULTI_SCALE_TRAINING must be 0 or 1" >&2; exit 2 ;;
esac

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
  USE_PRETRAIN NO_DW_PARALLEL CONCATENATION AMP CHECKPOINT USE_AUGMENTATION USE_MULTI_SCALE_TRAINING

  MODEL_TRACE
  CONDA_BASE CONDA_ENV_PREFIX PYTHON_BIN PYTHONNOUSERSITE
  PROJECT_DIR CUDA_VISIBLE_DEVICES
  DATASET TS RAND RUN_ID RUN_DIR
  LOG_DIR LOG_FILE PID_FILE DATASET_NAME DATA_ROOT OUTPUT_DIR
  IMG_SIZE BATCH_SIZE VAL_BATCH_SIZE MAX_EPOCHS BASE_LR
  WEIGHT_DECAY SUPERVISION NUM_WORKERS SEED DETERMINISTIC
  RUN_PURPOSE KERNEL_SIZES_DISPLAY SCALE_RATES_DISPLAY ENCODER EXPANSION_FACTOR
  LGAG_KS ACTIVATION_MSCB PRETRAINED_DIR CLIP SCHEDULER
  MIN_LR N_GPU VALIDATE_EVERY THRESHOLD MAX_TRAIN_BATCHES
  MAX_VALID_CASES DEVICE
)
{
  echo "[INFO] parameters:"
  for name in "${PARAM_NAMES[@]}"; do printf '[INFO] %-24s=%s\n' "$name" "${!name}"; done
  echo "---------------------------ready to train---------------------------------"
} | tee -a "${LOG_FILE}"

# 整个续行块是一条命令：nohup+后台运行，RUN_ID注入进程环境，stdout/stderr追加到同一日志，stdin接/dev/null。
# 固定传递[1,3,5]卷积核和0.75/1/1.25多尺度；调度器、阈值及其余变量显式传给train_isic.py。
nohup env RUN_ID="${RUN_ID}" "${PYTHON_BIN}" -u train_isic.py \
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
  --pretrained_dir "${PRETRAINED_DIR}" \
  --img_size "${IMG_SIZE}" \
  --batch_size "${BATCH_SIZE}" \
  --val_batch_size "${VAL_BATCH_SIZE}" \
  --max_epochs "${MAX_EPOCHS}" \
  --base_lr "${BASE_LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --clip "${CLIP}" \
  --scheduler "${SCHEDULER}" \
  --min_lr "${MIN_LR}" \
  --scale_rates "${SCALE_RATES_ARRAY[@]}" \
  --num_workers "${NUM_WORKERS}" \
  --n_gpu "${N_GPU}" \
  --seed "${SEED}" \
  --deterministic "${DETERMINISTIC}" \
  --validate_every "${VALIDATE_EVERY}" \
  --threshold "${THRESHOLD}" \
  --max_train_batches "${MAX_TRAIN_BATCHES}" \
  --max_valid_cases "${MAX_VALID_CASES}" \
  --device "${DEVICE}" \
  "${DDXX_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &

# 记录后台PID并报告日志、PID文件和输出目录；启动脚本退出码0仅表示任务已成功放入后台。
PID=$!

echo "[INFO] PID=${PID}"
echo "${PID}" > "${PID_FILE}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] RUN_OUTPUT=${RUN_DIR}"
