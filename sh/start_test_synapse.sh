#!/usr/bin/env bash
# Bash严格模式：测试准备阶段出现失败、未定义变量或失败管道时立即退出。
set -euo pipefail


PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"


cd "${PROJECT_DIR}"


# 创建测试日志目录；所有后台stdout/stderr会追加到该目录中的本次日志。






#205服务器
#CONDA_BASE="/home/elham/anaconda3"
#CONDA_ENV_PREFIX="/home/mlf/anaconda3/envs/sld_emcad"


#209服务器
#CONDA_BASE="/home/mlf/anaconda3"
#CONDA_ENV_PREFIX="/home/mlf/anaconda3/envs/sld_emcad"

#210服务器
#CONDA_BASE="/home/lzq/lzqEnvs/miniconda3"
#CONDA_ENV_PREFIX="/home/lzq/lzqEnvs/miniconda3/envs/sld_emcad"



#AI Station
CONDA_BASE="/root/anaconda3"
CONDA_ENV_PREFIX="/root/anaconda3/envs/sld_emcad"


source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_PREFIX}"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"

# Synapse 测试必须使用与训练一致的模型配置；默认从指定权重同目录读取配置。
# VOLUME_PATH 和 LIST_DIR 可在调用脚本时覆盖，用于指向服务器实际存放的完整病例及划分列表。
VOLUME_PATH="${VOLUME_PATH:-${PROJECT_DIR}/../../../../data/Synapse/test_vol_h5}"
LIST_DIR="${LIST_DIR:-${PROJECT_DIR}/../../../../data/Synapse/lists/lists_Synapse}"
DATASET="Synapse"
SAVE_PNG="${SAVE_PNG:-1}"
SAVE_NII="${SAVE_NII:-1}"
REPEAT_BENCHMARK="${REPEAT_BENCHMARK:-0}"
for flag in "$SAVE_PNG" "$SAVE_NII" "$REPEAT_BENCHMARK"; do
  [[ "$flag" =~ ^[01]$ ]] || { echo "[ERROR] export/benchmark flags must be 0 or 1"; exit 1; }
done
export MPLBACKEND=Agg
# Avoid native CPU thread multiplication across concurrent independent tests.
TEST_CPU_THREADS="${TEST_CPU_THREADS:-1}"
[[ "$TEST_CPU_THREADS" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] TEST_CPU_THREADS must be positive"; exit 1; }
export OMP_NUM_THREADS="$TEST_CPU_THREADS" MKL_NUM_THREADS="$TEST_CPU_THREADS"
export OPENBLAS_NUM_THREADS="$TEST_CPU_THREADS" ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$TEST_CPU_THREADS"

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
LOG_FILE="${RUN_DIR}/test.log"


PID_FILE="${RUN_DIR}/${RUN_ID}.pid"
EXIT_CODE_FILE="${RUN_DIR}/exit_code.txt"

PARAM_NAMES=(
  CONDA_BASE
  CONDA_ENV_PREFIX
  PROJECT_DIR
  LOG_DIR
  CUDA_VISIBLE_DEVICES
  CKPT
  TRAIN_CONFIG
  VOLUME_PATH
  LIST_DIR
  DATASET
  TS
  RAND
  LOG_FILE
  RUN_ID
  PID_FILE
  EXIT_CODE_FILE
  SAVE_PNG
  SAVE_NII
  REPEAT_BENCHMARK
  TEST_CPU_THREADS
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
nohup env RUN_ID="${RUN_ID}" bash "${PROJECT_DIR}/sh/test_supervisor.sh" "${PID_FILE}" "${EXIT_CODE_FILE}" python -u -X faulthandler test_synapse.py \
  --dataset "${DATASET}" \
  --checkpoint "${CKPT}" \
  --train_config "${TRAIN_CONFIG}" \
  --test_save_dir "${RUN_DIR}/outputs" \
  --volume_path "${VOLUME_PATH}" \
  --list_dir "${LIST_DIR}" \
  --save_png "${SAVE_PNG}" --save_nii "${SAVE_NII}" --repeat_benchmark "${REPEAT_BENCHMARK}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &


SUPERVISOR_PID=$!
echo "${SUPERVISOR_PID}" > "${RUN_DIR}/supervisor.pid"
for ((attempt=0; attempt<100; attempt++)); do
  [[ -s "${PID_FILE}" ]] && break
  kill -0 "${SUPERVISOR_PID}" 2>/dev/null || break
  sleep 0.02
done
[[ -s "${PID_FILE}" ]] || { echo "[ERROR] No Python PID; inspect ${LOG_FILE}"; exit 1; }
echo "[INFO] PID=$(cat "${PID_FILE}")"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] EXIT_CODE_FILE=${EXIT_CODE_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
