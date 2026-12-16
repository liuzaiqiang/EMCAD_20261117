#!/usr/bin/env bash
# Bash 严格模式：命令失败、未定义变量或管道中间失败时立即退出，避免带错误路径继续启动任务。
set -euo pipefail

# 1 records the first actual forward pass in each phase; 0 disables layer tracing.
export MODEL_TRACE="${MODEL_TRACE:-0}"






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





# 本次实验要验证的目的；也可在启动命令前用 RUN_PURPOSE=... 覆盖。
RUN_PURPOSE="${RUN_PURPOSE:-未填写（请设置 RUN_PURPOSE）}"






source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_PREFIX}"
export PYTHONNOUSERSITE=1
PYTHON_BIN="${PYTHON_BIN:-python}"


# 解析脚本所在目录为项目绝对路径，并切换过去，使后续相对路径和PID文件位置稳定。
#PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${PROJECT_DIR}"


export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
N_GPU="${N_GPU:-1}"


export PYTHONUNBUFFERED=1

SEED="${SEED:-2222}"
IMG_SIZE="${IMG_SIZE:-224}"
BATCH_SIZE="${BATCH_SIZE:-12}"
MAX_EPOCHS="${MAX_EPOCHS:-400}"

# ACDC 是4类心脏MRI分割；这些环境变量可在调用脚本前覆盖。
DATASET="ACDC"
BASE_LR="${BASE_LR:-1e-4}"
SUPERVISION="${SUPERVISION:-mutation}"
NUM_WORKERS="${NUM_WORKERS:-8}"
ENCODER="${ENCODER:-pvt_v2_b2}"
EXPANSION_FACTOR="${EXPANSION_FACTOR:-2}"
LGAG_KS="${LGAG_KS:-3}"
ACTIVATION_MSCB="${ACTIVATION_MSCB:-relu6}"
KERNEL_SIZES="${KERNEL_SIZES:-1 3 5}"
read -r -a KERNEL_SIZES_ARRAY <<< "${KERNEL_SIZES}"
(( ${#KERNEL_SIZES_ARRAY[@]} > 0 )) || { echo "[ERROR] KERNEL_SIZES must not be empty" >&2; exit 2; }
KERNEL_SIZES_DISPLAY="${KERNEL_SIZES_ARRAY[*]}"


DETERMINISTIC="${DETERMINISTIC:-1}"


# 数据根目录包含 train/valid/test；列表目录保存各划分病例名；模型输出固定写入 model_pth/ACDC。
ROOT_PATH="${ROOT_PATH:-${PROJECT_DIR}/../../../../data/ACDC}"
LIST_DIR="${LIST_DIR:-${ROOT_PATH}/lists_ACDC}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/model_pth/ACDC}"
PRETRAINED_DIR="${PRETRAINED_DIR:-${PROJECT_DIR}/../../../../pretrained_pth/pvt}"

# 启动前逐项验证训练/验证目录、列表和PVTv2-B2预训练权重；失败统一返回退出码1。
test -d "${ROOT_PATH}/train" || { echo "[ERROR] ROOT_PATH/train not found: ${ROOT_PATH}/train"; exit 1; }
test -d "${ROOT_PATH}/valid" || { echo "[ERROR] ROOT_PATH/valid not found: ${ROOT_PATH}/valid"; exit 1; }
test -f "${LIST_DIR}/train.txt" || { echo "[ERROR] train list not found: ${LIST_DIR}/train.txt"; exit 1; }
test -f "${LIST_DIR}/valid.txt" || { echo "[ERROR] valid list not found: ${LIST_DIR}/valid.txt"; exit 1; }
USE_PRETRAIN="${USE_PRETRAIN:-1}"
[[ "${USE_PRETRAIN}" =~ ^[01]$ ]] || { echo "[ERROR] USE_PRETRAIN must be 0 or 1" >&2; exit 2; }
if [[ -z "${RESUME_FROM:-}" && "${USE_PRETRAIN}" == 1 && "${ENCODER}" == pvt_v2_* ]]; then
  test -f "${PRETRAINED_DIR}/${ENCODER}.pth" || { echo "[ERROR] pretrained model not found: ${PRETRAINED_DIR}/${ENCODER}.pth" >&2; exit 1; }
fi

# 秒级时间戳加随机十六进制后缀组成唯一运行标识，避免并发启动相互覆盖日志/PID文件。
TS="$(date +%F_%H%M%S)"
RAND="$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"
RUN_ID="train_${DATASET}_${TS}_gpu_${CUDA_VISIBLE_DEVICES}_SEED_${SEED}_RAND_${RAND}"


# tee -a把配置写入日志；RUN_ID同时打印到终端，供stop_train_acdc.sh作为参数使用。
echo "[INFO] RUN_ID=${RUN_ID}"

source "${PROJECT_DIR}/sh/ddxx_options.sh"
ddxx_options train
test -f "${PROJECT_DIR}/train_acdc.py" || { echo "[ERROR] Missing Python entry" >&2; exit 2; }
"${PYTHON_BIN}" -m lib.ddxx_options "${DDXX_ARGS[@]}"
RUN_DIR="$("${PYTHON_BIN}" -m lib.experiment_paths \
  "${DDXX_OUTPUT_DIR}" "${DATASET}" "${DATASET}" "${ENCODER}" "${IMG_SIZE}" \
  "${BATCH_SIZE}" "${MAX_EPOCHS}" "${SUPERVISION}" "${BASE_LR}" "${EXPANSION_FACTOR}" \
  "${LGAG_KS}" "${ACTIVATION_MSCB}" "${SEED}" "${KERNEL_SIZES_ARRAY[@]}")"
# 与261114_topN_nrgz_mjzsy_CEPA一致：完整训练日志集中在项目根目录logs下。
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_${DATASET}_imgSize_${IMG_SIZE}_batchSize_${BATCH_SIZE}_lr_${BASE_LR}_max_epochs_${MAX_EPOCHS}_${TS}_RAND_${RAND}.log"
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
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
EXTRA_ARGS+=(--weight_decay "${WEIGHT_DECAY}")
VALIDATE_EVERY="${VALIDATE_EVERY:-1}"
EXTRA_ARGS+=(--validate_every "${VALIDATE_EVERY}")
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-8}"
EXTRA_ARGS+=(--inference_batch_size "${INFERENCE_BATCH_SIZE}")
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
EXTRA_ARGS+=(--max_train_batches "${MAX_TRAIN_BATCHES}")
MAX_VALID_VOLUMES="${MAX_VALID_VOLUMES:-0}"
EXTRA_ARGS+=(--max_valid_volumes "${MAX_VALID_VOLUMES}")
DEVICE="${DEVICE:-auto}"
EXTRA_ARGS+=(--device "${DEVICE}")

ADAM_BETA1="${ADAM_BETA1:-0.9}"
EXTRA_ARGS+=(--adam_beta1 "${ADAM_BETA1}")
ADAM_BETA2="${ADAM_BETA2:-0.999}"
EXTRA_ARGS+=(--adam_beta2 "${ADAM_BETA2}")
ADAM_EPS="${ADAM_EPS:-1e-8}"
EXTRA_ARGS+=(--adam_eps "${ADAM_EPS}")
USE_AUGMENTATION="${USE_AUGMENTATION:-1}"
EXTRA_ARGS+=(--use_augmentation "${USE_AUGMENTATION}")
ROT_FLIP_PROB="${ROT_FLIP_PROB:-0.5}"
EXTRA_ARGS+=(--rot_flip_prob "${ROT_FLIP_PROB}")
ROTATE_PROB="${ROTATE_PROB:-0.25}"
EXTRA_ARGS+=(--rotate_prob "${ROTATE_PROB}")
ROTATION_LIMIT="${ROTATION_LIMIT:-20}"
EXTRA_ARGS+=(--rotation_limit "${ROTATION_LIMIT}")
CE_WEIGHT="${CE_WEIGHT:-0.3}"
EXTRA_ARGS+=(--ce_weight "${CE_WEIGHT}")
DICE_WEIGHT="${DICE_WEIGHT:-0.7}"
EXTRA_ARGS+=(--dice_weight "${DICE_WEIGHT}")
VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-0}"
EXTRA_ARGS+=(--val_num_workers "${VAL_NUM_WORKERS}")

DICE_SMOOTH="${DICE_SMOOTH:-1e-5}"
EXTRA_ARGS+=(--dice_smooth "${DICE_SMOOTH}")

PIN_MEMORY="${PIN_MEMORY:-}"
if [[ -n "${PIN_MEMORY}" ]]; then EXTRA_ARGS+=(--pin_memory "${PIN_MEMORY}"); fi

OPTIMIZER="${OPTIMIZER:-adamw}"
MOMENTUM="${MOMENTUM:-0.9}"
NESTEROV="${NESTEROV:-0}"
ADAM_AMSGRAD="${ADAM_AMSGRAD:-0}"
EXTRA_ARGS+=(--optimizer "${OPTIMIZER}" --momentum "${MOMENTUM}" --nesterov "${NESTEROV}" --adam_amsgrad "${ADAM_AMSGRAD}")
SCHEDULER="${SCHEDULER:-constant}"
MIN_LR="${MIN_LR:-1e-6}"
COSINE_T_MAX="${COSINE_T_MAX:-}"
EXTRA_ARGS+=(--scheduler "${SCHEDULER}" --min_lr "${MIN_LR}")
if [[ -n "${COSINE_T_MAX}" ]]; then EXTRA_ARGS+=(--cosine_t_max "${COSINE_T_MAX}"); fi

PARAM_NAMES=(
  DDXX_MODE DDXX_CONFIG
  RESUME_ENABLED RESUME_SAVE_EVERY RESUME_FROM
  OPTIMIZER MOMENTUM NESTEROV ADAM_AMSGRAD SCHEDULER MIN_LR COSINE_T_MAX
  PIN_MEMORY
  DICE_SMOOTH
  ADAM_BETA1 ADAM_BETA2 ADAM_EPS USE_AUGMENTATION ROT_FLIP_PROB ROTATE_PROB ROTATION_LIMIT CE_WEIGHT DICE_WEIGHT VAL_NUM_WORKERS
  USE_PRETRAIN NO_DW_PARALLEL CONCATENATION AMP CHECKPOINT WEIGHT_DECAY VALIDATE_EVERY INFERENCE_BATCH_SIZE MAX_TRAIN_BATCHES MAX_VALID_VOLUMES DEVICE

  MODEL_TRACE
  CONDA_BASE CONDA_ENV_PREFIX PYTHON_BIN PYTHONNOUSERSITE
  PROJECT_DIR CUDA_VISIBLE_DEVICES
  DATASET TS RAND RUN_ID RUN_DIR
  LOG_DIR LOG_FILE PID_FILE SEED IMG_SIZE BATCH_SIZE
  MAX_EPOCHS BASE_LR SUPERVISION NUM_WORKERS N_GPU
  DETERMINISTIC LIST_DIR ROOT_PATH OUTPUT_DIR PRETRAINED_DIR
  ENCODER EXPANSION_FACTOR LGAG_KS ACTIVATION_MSCB RUN_PURPOSE
  KERNEL_SIZES_DISPLAY
)
{
  echo "[INFO] parameters:"
  for name in "${PARAM_NAMES[@]}"; do
    printf '[INFO] %-24s=%s\n' "$name" "${!name}"
  done
  echo "---------------------------ready to train---------------------------------"
} | tee -a "${LOG_FILE}"

# 整个反斜杠块是一条后台命令：nohup抵抗终端断开，env注入RUN_ID用于停止时核验进程身份。
# -u和PYTHONUNBUFFERED共同减少日志缓冲；stdout追加到日志，stderr合并，stdin断开，&立即返回控制权。
nohup env RUN_ID="${RUN_ID}" "${PYTHON_BIN}" -u train_acdc.py \
  --root_path "${ROOT_PATH}" \
  --list_dir "${LIST_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --run_dir "${RUN_DIR}" \
  --run_name "${RUN_ID}" \
  --encoder "${ENCODER}" \
  --pretrained_dir "${PRETRAINED_DIR}" \
  --kernel_sizes "${KERNEL_SIZES_ARRAY[@]}" \
  --expansion_factor "${EXPANSION_FACTOR}" \
  --lgag_ks "${LGAG_KS}" \
  --activation_mscb "${ACTIVATION_MSCB}" \
  --supervision "${SUPERVISION}" \
  --img_size "${IMG_SIZE}" \
  --batch_size "${BATCH_SIZE}" \
  --max_epochs "${MAX_EPOCHS}" \
  --base_lr "${BASE_LR}" \
  --num_workers "${NUM_WORKERS}" \
  --n_gpu "${N_GPU}" \
  --deterministic "${DETERMINISTIC}" \
  --seed "${SEED}" \
  "${DDXX_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &

# 保存刚启动后台任务的PID；脚本本身成功结束不代表训练完成，只表示启动和PID记录成功。
PID=$!
echo "[INFO] PID=${PID}"
echo "${PID}" > "${PID_FILE}"
# 输出PID文件和日志位置，方便监控及后续停止。
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] RUN_OUTPUT=${RUN_DIR}"
