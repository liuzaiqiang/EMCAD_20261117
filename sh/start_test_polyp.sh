#!/usr/bin/env bash
# Bash严格模式确保参数准备和路径校验失败时不会继续启动测试。
set -euo pipefail

# 1 records the first actual forward pass in each phase; 0 disables layer tracing.
export MODEL_TRACE="${MODEL_TRACE:-0}"
# 研究模块独立开关；测试 auto 从训练 config.json 恢复；也可显式设置 0/1。
export RESEARCH_A="${RESEARCH_A:-auto}"
export RESEARCH_B="${RESEARCH_B:-auto}"
export CONDA_BASE CONDA_ENV_PREFIX

# 切换到脚本所在项目根，使数据、日志和PID路径可预测。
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
PYTHON_BIN="${PYTHON_BIN:-${CONDA_ENV_PREFIX}/bin/python}"
PYTHON_BIN="$(command -v "${PYTHON_BIN}")" || { echo "[ERROR] Python interpreter not found" >&2; exit 1; }
[[ -x "${PYTHON_BIN}" ]] || { echo "[ERROR] Python is not executable: ${PYTHON_BIN}" >&2; exit 1; }
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"


# 选择GPU并关闭Python标准流缓冲。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
export PYTHONUNBUFFERED=1

# DATASET_NAME选择具体息肉数据集，SPLIT只允许val或test。
DATASET="${DATASET:-Polyp}"
DATASET_NAME="${DATASET_NAME:-ClinicDB}"
SPLIT="${SPLIT:-test}"

# 推理批量、DataLoader、二值阈值、病例上限、随机性和设备参数；输入尺寸由训练配置恢复。
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
THRESHOLD="${THRESHOLD:-0.5}"
MAX_CASES="${MAX_CASES:-0}"
DETERMINISTIC="${DETERMINISTIC:-1}"

DEVICE="${DEVICE:-cuda}"
# CKPT默认空，必须由调用者显式提供；DATA_ROOT指向prepared数据根。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/polyp/target}"
# 默认在 Polyp 对应的训练输出目录中查找 best.pth；CKPT 非空时优先使用调用者明确指定的路径。
CKPT="${CKPT:-}"

# 数据集名只允许安全文件名字符，防止拼接出意外路径。
[[ "${DATASET_NAME}" =~ ^[A-Za-z0-9._-]+$ ]] || {
  echo "[ERROR] invalid DATASET_NAME: ${DATASET_NAME}"
  exit 1
}

# case块限制划分名；非法值以退出码1结束。
case "${SPLIT}" in
  val|test)
    ;;
  *)
    echo "[ERROR] SPLIT must be val or test"
    exit 1
    ;;
esac

# 检查点为空或文件不存在都会打印用法示例并退出1。
if [[ -z "${CKPT}" || ! -f "${CKPT}" ]]; then
  echo "[ERROR] CKPT is missing or does not exist: ${CKPT}"
  echo "[ERROR] Example:"
  echo "CKPT=/absolute/path/to/best.pth DATASET_NAME=ClinicDB bash start_test_polyp.sh"
  exit 1
fi

# 验证所选划分的图像和掩膜目录存在。
test -d "${DATA_ROOT}/${DATASET_NAME}/${SPLIT}/images" || {
  echo "[ERROR] images directory not found"
  exit 1
}

test -d "${DATA_ROOT}/${DATASET_NAME}/${SPLIT}/masks" || {
  echo "[ERROR] masks directory not found"
  exit 1
}

# 把检查点目录和文件名规范成绝对路径，避免后台进程受工作目录变化影响。
CKPT_DIR="$(cd "$(dirname "${CKPT}")" && pwd)"
CKPT="${CKPT_DIR}/$(basename "${CKPT}")"
CONFIG_FILE="${CKPT_DIR}/config.json"
test -f "${CONFIG_FILE}" || {
  echo "[ERROR] checkpoint config not found: ${CONFIG_FILE}"
  exit 1
}

# 默认把预测、概率图和CSV写在检查点旁边，便于模型与结果一一对应。

# 时间戳和随机后缀生成唯一RUN_ID、日志名和PID文件。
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

# 把实际解析后的路径写入日志；网络设置由检查点配置文件管理。
SEED="${SEED:-2222}"
SAVE_PROBABILITIES="${SAVE_PROBABILITIES:-1}"
NO_SAVE_PREDICTIONS="${NO_SAVE_PREDICTIONS:-0}"
EXTRA_TEST_ARGS=()
for flag in SAVE_PROBABILITIES NO_SAVE_PREDICTIONS; do
  [[ "${!flag}" =~ ^[01]$ ]] || { echo "[ERROR] $flag must be 0 or 1" >&2; exit 2; }
done
[[ "$SAVE_PROBABILITIES" == 0 ]] || EXTRA_TEST_ARGS+=(--save_probabilities)
[[ "$NO_SAVE_PREDICTIONS" == 0 ]] || EXTRA_TEST_ARGS+=(--no_save_predictions)

PARAM_NAMES=(
  SEED SAVE_PROBABILITIES NO_SAVE_PREDICTIONS
  MODEL_TRACE RESEARCH_A RESEARCH_B
  CONDA_BASE CONDA_ENV_PREFIX PYTHON_BIN PYTHONNOUSERSITE
  PROJECT_DIR CUDA_VISIBLE_DEVICES
  DATASET TS RAND RUN_ID RUN_DIR
  LOG_FILE PID_FILE DATASET_NAME SPLIT DATA_ROOT
  CKPT CONFIG_FILE TEST_SAVE_DIR OUTPUT_CSV CKPT_DIR
  INFERENCE_BATCH_SIZE NUM_WORKERS THRESHOLD DETERMINISTIC MAX_CASES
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

# 单个多行命令块：nohup+后台执行，RUN_ID注入进程环境，-u关闭Python缓冲。
# --save_probabilities要求同时保存归一化概率图；stdout/stderr追加日志，stdin断开。
EXIT_CODE_FILE="${PID_FILE%.pid}.exit_code"
nohup env RUN_ID="${RUN_ID}" bash "${PROJECT_DIR}/sh/test_supervisor.sh" "${PID_FILE}" "${EXIT_CODE_FILE}" "${PYTHON_BIN}" -u -X faulthandler test_polyp.py \
  --checkpoint "${CKPT}" \
  --seed "${SEED}" \
  "${EXTRA_TEST_ARGS[@]}" \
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
  >> "${LOG_FILE}" 2>&1 < /dev/null &

# 保存后台PID；stop_test_polyp.sh会核验PID文件和/proc中的RUN_ID后再发送信号。
PID=$!
source "${PROJECT_DIR}/sh/launch_health.sh"
emcad_confirm_launch "${PID}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] OUTPUT_CSV=${OUTPUT_CSV}"
echo "[INFO] PREDICTIONS=${TEST_SAVE_DIR}"
