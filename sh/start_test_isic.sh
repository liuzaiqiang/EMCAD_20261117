#!/usr/bin/env bash
# Bash严格模式防止缺参数、坏路径或失败管道被静默忽略。
set -euo pipefail

# 1 records the first actual forward pass in each phase; 0 disables layer tracing.
export MODEL_TRACE="${MODEL_TRACE:-0}"

# 获取项目根绝对路径并切换过去，统一相对路径解析。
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


# 限定GPU并使测试日志无缓冲写出。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
export PYTHONUNBUFFERED=1

# 选择ISIC版本和val/test划分。
DATASET="ISIC"
DATASET_NAME="${DATASET_NAME:-ISIC2018}"
SPLIT="${SPLIT:-test}"

# 推理批量、工作进程、阈值、病例上限、可复现性和设备选择。
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
THRESHOLD="${THRESHOLD:-0.5}"
MAX_CASES="${MAX_CASES:-0}"
DETERMINISTIC="${DETERMINISTIC:-1}"
DEVICE="${DEVICE:-cuda}"

# CKPT必须显式提供；prepared数据位于DATA_ROOT/<ISIC版本>/<划分>。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/isic/target}"
# 默认在 ISIC 对应的训练输出目录中查找 best.pth；CKPT 非空时优先使用调用者明确指定的路径。
CKPT="${CKPT:-}"

# 两个case块分别限定合法数据集和划分，非法输入统一退出1。
case "${DATASET_NAME}" in
  ISIC2017|ISIC2018)
    ;;
  *)
    echo "[ERROR] DATASET_NAME must be ISIC2017 or ISIC2018"
    exit 1
    ;;
esac

case "${SPLIT}" in
  val|test)
    ;;
  *)
    echo "[ERROR] SPLIT must be val or test"
    exit 1
    ;;
esac

# 检查点为空或不存在时打印可直接参考的启动示例。
if [[ -z "${CKPT}" || ! -f "${CKPT}" ]]; then
  echo "[ERROR] CKPT is missing or does not exist: ${CKPT}"
  echo "[ERROR] Example:"
  echo "CKPT=/absolute/path/to/best.pth DATASET_NAME=ISIC2018 bash start_test_isic.sh"
  exit 1
fi

# 检查所选划分的图像和掩膜目录。
test -d "${DATA_ROOT}/${DATASET_NAME}/${SPLIT}/images" || {
  echo "[ERROR] images directory not found:"
  echo "${DATA_ROOT}/${DATASET_NAME}/${SPLIT}/images"
  exit 1
}

test -d "${DATA_ROOT}/${DATASET_NAME}/${SPLIT}/masks" || {
  echo "[ERROR] masks directory not found:"
  echo "${DATA_ROOT}/${DATASET_NAME}/${SPLIT}/masks"
  exit 1
}

# 规范检查点绝对路径，并要求同目录config.json记录训练时模型配置。
CKPT_DIR="$(cd "$(dirname "${CKPT}")" && pwd)"
CKPT="${CKPT_DIR}/$(basename "${CKPT}")"
CONFIG_FILE="${CKPT_DIR}/config.json"

# 缺少config.json时无法可靠重建训练架构，因此退出1。
test -f "${CONFIG_FILE}" || {
  echo "[ERROR] checkpoint config not found:"
  echo "${CONFIG_FILE}"
  exit 1
}

# 默认输出目录和CSV放在检查点目录旁，环境变量可覆盖。

# 生成唯一RUN_ID并建立日志/PID关联。
TS="$(date +%F_%H%M%S)"
RAND="$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"

RUN_ID="test_${DATASET}_${DATASET_NAME}_${SPLIT}_${TS}_gpu${CUDA_VISIBLE_DEVICES}_RAND${RAND}"
RUN_DIR="${CKPT_DIR}/test_results/${RUN_ID}"
LOG_DIR="${RUN_DIR}"
mkdir -p "${CKPT_DIR}/test_results"
mkdir "${RUN_DIR}"
TEST_SAVE_DIR="${RUN_DIR}/outputs"
OUTPUT_CSV="${RUN_DIR}/test_metrics.csv"
LOG_FILE="${RUN_DIR}/test.log"
PID_FILE="${RUN_DIR}/${RUN_ID}.pid"

# 将路径、阈值和RUN_ID追加到日志，方便复核本次评估配置。
# 启动命令可覆盖的额外参数（未指定时保持原有行为）。
NO_DW_PARALLEL="${NO_DW_PARALLEL:-0}"
CONCATENATION="${CONCATENATION:-0}"
SAVE_PROBABILITIES="${SAVE_PROBABILITIES:-1}"
NO_SAVE_PREDICTIONS="${NO_SAVE_PREDICTIONS:-0}"
ENCODER="${ENCODER:-}"
EXPANSION_FACTOR="${EXPANSION_FACTOR:-}"
LGAG_KS="${LGAG_KS:-}"
ACTIVATION_MSCB="${ACTIVATION_MSCB:-}"
PRETRAINED_DIR="${PRETRAINED_DIR:-}"
IMG_SIZE="${IMG_SIZE:-}"
SEED="${SEED:-}"
MERGE_INSTANCE_MASKS="${MERGE_INSTANCE_MASKS:-}"
KERNEL_SIZES="${KERNEL_SIZES:-}"
OVERRIDE_FLAGS=()
case "${NO_DW_PARALLEL}" in
  0) ;;
  1) OVERRIDE_FLAGS+=(--no_dw_parallel) ;;
  *) echo "[ERROR] NO_DW_PARALLEL must be 0 or 1" >&2; exit 2 ;;
esac
case "${CONCATENATION}" in
  0) ;;
  1) OVERRIDE_FLAGS+=(--concatenation) ;;
  *) echo "[ERROR] CONCATENATION must be 0 or 1" >&2; exit 2 ;;
esac
case "${SAVE_PROBABILITIES}" in
  0) ;;
  1) OVERRIDE_FLAGS+=(--save_probabilities) ;;
  *) echo "[ERROR] SAVE_PROBABILITIES must be 0 or 1" >&2; exit 2 ;;
esac
case "${NO_SAVE_PREDICTIONS}" in
  0) ;;
  1) OVERRIDE_FLAGS+=(--no_save_predictions) ;;
  *) echo "[ERROR] NO_SAVE_PREDICTIONS must be 0 or 1" >&2; exit 2 ;;
esac
if [[ -n "${ENCODER}" ]]; then OVERRIDE_FLAGS+=(--encoder "${ENCODER}"); fi
if [[ -n "${EXPANSION_FACTOR}" ]]; then OVERRIDE_FLAGS+=(--expansion_factor "${EXPANSION_FACTOR}"); fi
if [[ -n "${LGAG_KS}" ]]; then OVERRIDE_FLAGS+=(--lgag_ks "${LGAG_KS}"); fi
if [[ -n "${ACTIVATION_MSCB}" ]]; then OVERRIDE_FLAGS+=(--activation_mscb "${ACTIVATION_MSCB}"); fi
if [[ -n "${PRETRAINED_DIR}" ]]; then OVERRIDE_FLAGS+=(--pretrained_dir "${PRETRAINED_DIR}"); fi
if [[ -n "${IMG_SIZE}" ]]; then OVERRIDE_FLAGS+=(--img_size "${IMG_SIZE}"); fi
if [[ -n "${SEED}" ]]; then OVERRIDE_FLAGS+=(--seed "${SEED}"); fi
if [[ -n "${MERGE_INSTANCE_MASKS}" ]]; then OVERRIDE_FLAGS+=(--merge_instance_masks "${MERGE_INSTANCE_MASKS}"); fi
if [[ -n "${KERNEL_SIZES}" ]]; then
  read -r -a OVERRIDE_LIST <<< "${KERNEL_SIZES}"
  OVERRIDE_FLAGS+=(--kernel_sizes "${OVERRIDE_LIST[@]}")
fi

PARAM_NAMES=(
  NO_DW_PARALLEL CONCATENATION SAVE_PROBABILITIES NO_SAVE_PREDICTIONS ENCODER EXPANSION_FACTOR LGAG_KS ACTIVATION_MSCB PRETRAINED_DIR IMG_SIZE SEED MERGE_INSTANCE_MASKS KERNEL_SIZES
  MODEL_TRACE
  CONDA_BASE CONDA_ENV_PREFIX PYTHON_BIN PYTHONNOUSERSITE
  PROJECT_DIR CUDA_VISIBLE_DEVICES
  DATASET TS RAND RUN_ID RUN_DIR
  LOG_FILE PID_FILE DATASET_NAME SPLIT DATA_ROOT
  CKPT CONFIG_FILE TEST_SAVE_DIR OUTPUT_CSV THRESHOLD
  CKPT_DIR INFERENCE_BATCH_SIZE NUM_WORKERS DETERMINISTIC MAX_CASES
  DEVICE
)
{
  echo "[INFO] parameters:"
  for name in "${PARAM_NAMES[@]}"; do printf '[INFO] %-24s=%s\n' "$name" "${!name}"; done
  echo "---------------------------ready to test----------------------------------"
} | tee -a "${LOG_FILE}"
: <<'REMOVED_LOG_LINES'
echo "[INFO] RUN_ID=${RUN_ID}"

REMOVED_LOG_LINES

# 整个续行块是一条nohup后台命令；模型结构由检查点旁config.json在test_isic.py中恢复。
# 输出、错误、输入和RUN_ID的处理方式与其他启动器一致；--save_probabilities额外导出概率图。
nohup env RUN_ID="${RUN_ID}" "${PYTHON_BIN}" -u test_isic.py \
  --checkpoint "${CKPT}" \
  --data_root "${DATA_ROOT}" \
  --dataset_name "${DATASET_NAME}" \
  --split "${SPLIT}" \
  --output_dir "${TEST_SAVE_DIR}" \
  --output_csv "${OUTPUT_CSV}" \
  --inference_batch_size "${INFERENCE_BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --threshold "${THRESHOLD}" \
  --deterministic "${DETERMINISTIC}" \
  --max_cases "${MAX_CASES}" \
  --device "${DEVICE}" \
  "${OVERRIDE_FLAGS[@]}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &

# 获取后台PID、写PID文件并报告日志及结果目录。
PID=$!

echo "[INFO] PID=${PID}"
echo "${PID}" > "${PID_FILE}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] OUTPUT_CSV=${OUTPUT_CSV}"
echo "[INFO] PREDICTIONS=${TEST_SAVE_DIR}"
