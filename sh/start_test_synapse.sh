#!/usr/bin/env bash
# Bash严格模式：测试准备阶段出现失败、未定义变量或失败管道时立即退出。
set -euo pipefail

# 1 records the first actual forward pass in each phase; 0 disables layer tracing.
export MODEL_TRACE="${MODEL_TRACE:-0}"
export MPLBACKEND="${MPLBACKEND:-Agg}"


PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"


cd "${PROJECT_DIR}"


# 创建测试日志目录；所有后台stdout/stderr会追加到该目录中的本次日志。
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



# Synapse 测试必须使用与训练一致的模型配置；默认从指定权重同目录读取配置。
# VOLUME_PATH 和 LIST_DIR 可在调用脚本时覆盖，用于指向服务器实际存放的完整病例及划分列表。
VOLUME_PATH="${VOLUME_PATH:-${PROJECT_DIR}/../../../../data/Synapse/test_vol_h5}"
LIST_DIR="${LIST_DIR:-${PROJECT_DIR}/../../../../data/Synapse/lists/lists_Synapse}"
DATASET="Synapse"
SAVE_PNG="${SAVE_PNG:-1}"
EXPORT_FLAGS=()
case "${SAVE_PNG}" in
  0) EXPORT_FLAGS+=(--no-save-png) ;;
  1) ;;
  *) echo "[ERROR] SAVE_PNG must be 0 or 1" >&2; exit 2 ;;
esac

# 必须明确指定要测试的权重，兼容 best.pth 和动态前 N 文件。
CKPT="${CKPT:-}"

if [[ -z "${CKPT}" || ! -f "${CKPT}" ]]; then
  echo "[ERROR] CKPT is missing or does not exist: ${CKPT}"
  echo "[ERROR] Example: CKPT=/absolute/path/to/epoch_176_valdice_84.0600_valhd95_11.4000.pth bash sh/start_test_synapse.sh"
  exit 1
fi

# 将 checkpoint 转为绝对路径，确保其相邻 config.json 可从任意工作目录稳定定位。
CKPT="$(realpath "${CKPT}")"
CKPT_DIR="$(dirname "${CKPT}")"
# 每个训练实验目录由 train_synapse.py 保存候选权重和 config.json。
TRAIN_CONFIG="${TRAIN_CONFIG:-$(dirname "${CKPT}")/config.json}"
test -f "${TRAIN_CONFIG}" || {
  echo "[ERROR] Training config not found: ${TRAIN_CONFIG}"
  echo "[ERROR] Expected config.json next to the selected checkpoint, or set TRAIN_CONFIG explicitly."
  exit 1
}

# 在启动 Python 前验证完整病例数据目录和 test_vol.txt 列表，错误时给出明确路径。
test -d "${VOLUME_PATH}" || { echo "[ERROR] VOLUME_PATH not found: ${VOLUME_PATH}"; exit 1; }
test -f "${LIST_DIR}/test_vol.txt" || { echo "[ERROR] test_vol.txt not found: ${LIST_DIR}/test_vol.txt"; exit 1; }


TS="$(date +%F_%H%M%S)"
RAND="$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"
RUN_ID="test_${DATASET}_${TS}_gpu_${CUDA_VISIBLE_DEVICES}_RAND_${RAND}"
RUN_DIR="${CKPT_DIR}/test_results/${RUN_ID}"
LOG_DIR="${RUN_DIR}"
mkdir -p "${CKPT_DIR}/test_results"
mkdir "${RUN_DIR}"
TEST_SAVE_DIR="${RUN_DIR}/outputs"
LOG_FILE="${RUN_DIR}/test.log"


PID_FILE="${RUN_DIR}/${RUN_ID}.pid"
EXIT_CODE_FILE="${RUN_DIR}/${RUN_ID}.exit_code"

# 启动命令可覆盖的额外参数（未指定时保持原有行为）。
NO_DW_PARALLEL="${NO_DW_PARALLEL:-0}"
CONCATENATION="${CONCATENATION:-0}"
SAVE_VOLUMES="${SAVE_VOLUMES:-1}"
DETERMINISTIC="${DETERMINISTIC:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
Z_SPACING="${Z_SPACING:-1}"
case "${SAVE_VOLUMES}" in 0|1) ;; *) echo "[ERROR] SAVE_VOLUMES must be 0 or 1" >&2; exit 2 ;; esac
NO_SAVE_VOLUMES="$((1-SAVE_VOLUMES))"
ENCODER="${ENCODER:-}"
EXPANSION_FACTOR="${EXPANSION_FACTOR:-}"
LGAG_KS="${LGAG_KS:-}"
ACTIVATION_MSCB="${ACTIVATION_MSCB:-}"
PRETRAINED_DIR="${PRETRAINED_DIR:-}"
IMG_SIZE="${IMG_SIZE:-}"
SEED="${SEED:-}"
NUM_CLASSES="${NUM_CLASSES:-}"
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
case "${NO_SAVE_VOLUMES}" in
  0) ;;
  1) OVERRIDE_FLAGS+=(--no-save-volumes) ;;
  *) echo "[ERROR] NO_SAVE_VOLUMES must be 0 or 1" >&2; exit 2 ;;
esac
if [[ -n "${ENCODER}" ]]; then OVERRIDE_FLAGS+=(--encoder "${ENCODER}"); fi
if [[ -n "${EXPANSION_FACTOR}" ]]; then OVERRIDE_FLAGS+=(--expansion_factor "${EXPANSION_FACTOR}"); fi
if [[ -n "${LGAG_KS}" ]]; then OVERRIDE_FLAGS+=(--lgag_ks "${LGAG_KS}"); fi
if [[ -n "${ACTIVATION_MSCB}" ]]; then OVERRIDE_FLAGS+=(--activation_mscb "${ACTIVATION_MSCB}"); fi
if [[ -n "${PRETRAINED_DIR}" ]]; then OVERRIDE_FLAGS+=(--pretrained_dir "${PRETRAINED_DIR}"); fi
if [[ -n "${IMG_SIZE}" ]]; then OVERRIDE_FLAGS+=(--img_size "${IMG_SIZE}"); fi
if [[ -n "${SEED}" ]]; then OVERRIDE_FLAGS+=(--seed "${SEED}"); fi
if [[ -n "${NUM_CLASSES}" ]]; then OVERRIDE_FLAGS+=(--num_classes "${NUM_CLASSES}"); fi
if [[ -n "${KERNEL_SIZES}" ]]; then
  read -r -a OVERRIDE_LIST <<< "${KERNEL_SIZES}"
  OVERRIDE_FLAGS+=(--kernel_sizes "${OVERRIDE_LIST[@]}")
fi

PARAM_NAMES=(
  NO_DW_PARALLEL CONCATENATION SAVE_VOLUMES DETERMINISTIC NUM_WORKERS Z_SPACING NO_SAVE_VOLUMES ENCODER EXPANSION_FACTOR LGAG_KS ACTIVATION_MSCB PRETRAINED_DIR IMG_SIZE SEED NUM_CLASSES KERNEL_SIZES
  MODEL_TRACE
  CONDA_BASE CONDA_ENV_PREFIX PYTHON_BIN PYTHONNOUSERSITE
  PROJECT_DIR CUDA_VISIBLE_DEVICES
  DATASET TS RAND RUN_ID RUN_DIR
  LOG_FILE PID_FILE LOG_DIR CKPT TRAIN_CONFIG
  VOLUME_PATH LIST_DIR CKPT_DIR TEST_SAVE_DIR SAVE_PNG
)

{
  echo "[INFO] parameters:"
  for name in "${PARAM_NAMES[@]}"; do
    printf '[INFO] %-24s=%s\n' "$name" "${!name}"
  done
  echo "---------------------------ready to run---------------------------------"
} | tee -a "${LOG_FILE}"


# 整个反斜杠块是一条测试命令：nohup抵抗终端断开，env写入RUN_ID供停止时核验进程身份。
# 测试模型参数和输入尺寸从 TRAIN_CONFIG 自动恢复；本启动器只传 checkpoint 与测试数据位置。
# stdout/stderr 写入同一测试日志，stdin 断开，末尾 & 让启动器立即返回。
nohup env RUN_ID="${RUN_ID}" bash "${PROJECT_DIR}/sh/test_supervisor.sh" "${PID_FILE}" "${EXIT_CODE_FILE}" "${PYTHON_BIN}" -u -X faulthandler test_synapse.py \
  --dataset "${DATASET}" \
  --checkpoint "${CKPT}" \
  --train_config "${TRAIN_CONFIG}" \
  --test_save_dir "${TEST_SAVE_DIR}" \
  --volume_path "${VOLUME_PATH}" \
  --list_dir "${LIST_DIR}" \
  "${EXPORT_FLAGS[@]}" \
  --deterministic "${DETERMINISTIC}" \
  --num_workers "${NUM_WORKERS}" \
  --z_spacing "${Z_SPACING}" \
  "${OVERRIDE_FLAGS[@]}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &


SUPERVISOR_PID=$!
echo "${SUPERVISOR_PID}" > "${RUN_DIR}/supervisor.pid"
for ((attempt=0; attempt<100; attempt++)); do
  [[ -s "${PID_FILE}" ]] && break
  kill -0 "${SUPERVISOR_PID}" 2>/dev/null || break
  sleep 0.02
done
if [[ ! -s "${PID_FILE}" ]]; then
  echo "[ERROR] Test supervisor failed to publish Python PID; inspect ${LOG_FILE}" >&2
  exit 1
fi
echo "[INFO] PID=$(cat "${PID_FILE}")"
echo "[INFO] SUPERVISOR_PID=${SUPERVISOR_PID}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] EXIT_CODE_FILE=${EXIT_CODE_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
