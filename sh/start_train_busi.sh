#!/usr/bin/env bash
# 严格模式使未定义变量、命令失败和管道中间失败都能立即暴露。
set -euo pipefail

# 1 records the first actual forward pass in each phase; 0 disables layer tracing.
export MODEL_TRACE="${MODEL_TRACE:-0}"


# ==================== 创新模块开关（消融实验） ====================
# 直接修改下面两行默认值（:-1 改为 :-0）；命令行同名环境变量优先。
export DYSAMPLE_ENABLED="${DYSAMPLE_ENABLED:-1}"  # 动态上采样：0关闭，1开启
export POINTREND_ENABLED="${POINTREND_ENABLED:-1}"  # 困难点细化：0关闭，1开启
# RCPS 困难点比例课程调度。仅训练启用，默认关闭。
export MECHANISM_ENABLED="${MECHANISM_ENABLED-0}"
case "$MECHANISM_ENABLED" in
  0) ;;
  1) export MECHANISM_STRENGTH="${MECHANISM_STRENGTH-0.25}" ;;
  *) echo "MECHANISM_ENABLED must be 0 or 1" >&2; exit 2 ;;
esac
if [[ "$MECHANISM_ENABLED" == 1 && "$POINTREND_ENABLED" != 1 ]]; then
  echo "MECHANISM_ENABLED=1 requires POINTREND_ENABLED=1" >&2
  exit 2
fi


# 选择GPU并让Python输出不缓冲，减少日志延迟。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-1}"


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


# 00=基线；10=仅第一个模块；01=仅第二个模块；11=两个模块。
case "${DYSAMPLE_ENABLED}" in
  0|1) ;;
  *) echo "[ERROR] DYSAMPLE_ENABLED 只能为0或1，当前值：${DYSAMPLE_ENABLED}" >&2; exit 2 ;;
esac
case "${POINTREND_ENABLED}" in
  0|1) ;;
  *) echo "[ERROR] POINTREND_ENABLED 只能为0或1，当前值：${POINTREND_ENABLED}" >&2; exit 2 ;;
esac
# ================================================================

# 本次实验要验证的目的；也可在启动命令前用 RUN_PURPOSE=... 覆盖。
RUN_PURPOSE="${RUN_PURPOSE:-未填写（请设置 RUN_PURPOSE）}"

# 获取脚本目录绝对路径并切换到项目根，统一后续相对路径语义。
#PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"


cd "${PROJECT_DIR}"






source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_PREFIX}"
export PYTHONNOUSERSITE=1
PYTHON_BIN="${PYTHON_BIN:-python}"



N_GPU="${N_GPU:-1}"
export PYTHONUNBUFFERED=1

# BUSI启动器只接受固定数据集名BUSI。
DATASET="BUSI"
DATASET_NAME="${DATASET_NAME:-BUSI}"

# BUSI论文设置使用256输入并关闭多尺度；其余训练、优化、阈值和调度参数可外部覆盖。
IMG_SIZE="${IMG_SIZE:-256}"
BATCH_SIZE="${BATCH_SIZE:-16}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-16}"
MAX_EPOCHS="${MAX_EPOCHS:-200}"
BASE_LR="${BASE_LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
CLIP="${CLIP:-0.5}"
THRESHOLD="${THRESHOLD:-0.5}"
SCHEDULER="${SCHEDULER:-constant}"
MIN_LR="${MIN_LR:-1e-6}"

# DataLoader、随机性、验证/保存周期、调试上限和设备选择。
NUM_WORKERS="${NUM_WORKERS:-8}"
read -r -a KERNEL_SIZES <<< "${KERNEL_SIZES[*]:-1 3 5}"
KERNEL_SIZES_DISPLAY="${KERNEL_SIZES[*]}"
DETERMINISTIC="${DETERMINISTIC:-1}"
SEED="${SEED:-2222}"
VALIDATE_EVERY="${VALIDATE_EVERY:-1}"
# 中间 epoch_N.pth 保存已停用；保留原配置便于审核。
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
MAX_VALID_CASES="${MAX_VALID_CASES:-0}"
DEVICE="${DEVICE:-cuda}"

# EMCAD结构及二分类监督参数。
ENCODER="${ENCODER:-pvt_v2_b2}"
EXPANSION_FACTOR="${EXPANSION_FACTOR:-2}"
LGAG_KS="${LGAG_KS:-3}"
ACTIVATION_MSCB="${ACTIVATION_MSCB:-relu6}"
SUPERVISION="${SUPERVISION:-paper}"


# DATA_ROOT 指向直接包含 train、val 和划分清单的 BUSI 目录。
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../../../../data/busi/target}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/model_pth}"
PRETRAINED_DIR="${PRETRAINED_DIR:-${PROJECT_DIR}/../../../../pretrained_pth/pvt}"

# 非BUSI名称立即以退出码1停止，避免路径和数据协议不一致。
if [[ "${DATASET_NAME}" != "BUSI" ]]; then
  echo "[ERROR] DATASET_NAME must be BUSI"
  exit 1
fi

DATA_ROOT="$("${PYTHON_BIN}" -c 'import sys; from lib.project_paths import resolve_busi_dataset_root; print(resolve_busi_dataset_root(sys.argv[1]))' "${DATA_ROOT}")"

# 整个for续行块列出训练/验证图像掩膜及划分元数据；循环逐项检查存在性，缺一即退出1。
for REQUIRED in \
  "${DATA_ROOT}/train/images" \
  "${DATA_ROOT}/train/masks" \
  "${DATA_ROOT}/val/images" \
  "${DATA_ROOT}/val/masks" \
  "${DATA_ROOT}/manifest.csv" \
  "${DATA_ROOT}/split_summary.json"
do
  if [[ ! -e "${REQUIRED}" ]]; then
    echo "[ERROR] required BUSI path not found:"
    echo "${REQUIRED}"
    exit 1
  fi
done

# 仅 PVTv2 编码器检查本地预训练权重。
if [[ "${ENCODER}" == pvt_v2_* ]]; then
  test -f "${PRETRAINED_DIR}/${ENCODER}.pth" || {
    echo "[ERROR] pretrained model not found:"
    echo "${PRETRAINED_DIR}/${ENCODER}.pth"
    exit 1
  }
fi

# 确保模型输出根目录存在。

# 时间戳和系统随机后缀共同生成不会轻易冲突的RUN_ID。
TS="$(date +%F_%H%M%S)"
RAND="$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"

# RUN_ID关联日志、PID、Python输出目录和/proc中的进程环境标识。
RUN_ID="train_${DATASET}_${TS}_gpu${CUDA_VISIBLE_DEVICES}_SEED${SEED}_RAND${RAND}"

# 把实际启动配置记录到日志；BUSI多尺度禁用状态也显式写入。
RUN_DIR="$("${PYTHON_BIN}" -m lib.experiment_paths \
  "${OUTPUT_DIR}" "${DATASET}" "${DATASET_NAME}" "${ENCODER}" "${IMG_SIZE}" \
  "${BATCH_SIZE}" "${MAX_EPOCHS}" "${SUPERVISION}" "${BASE_LR}" "${EXPANSION_FACTOR}" \
  "${LGAG_KS}" "${ACTIVATION_MSCB}" "${SEED}" "${KERNEL_SIZES[@]}")"
# 与261114_topN_nrgz_mjzsy_CEPA一致：完整训练日志集中在项目根目录logs下。
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${RUN_ID}__imgSize${IMG_SIZE}_batchSize${BATCH_SIZE}_lr${BASE_LR}_epo${MAX_EPOCHS}.log"
PID_FILE="${RUN_DIR}/${RUN_ID}.pid"

MULTI_SCALE=disabled_for_BUSI
# 启动命令可覆盖的额外参数（未指定时保持原有行为）。
USE_PRETRAIN="${USE_PRETRAIN:-1}"
case "${USE_PRETRAIN}" in 0|1) ;; *) echo "[ERROR] USE_PRETRAIN must be 0 or 1" >&2; exit 2 ;; esac
NO_PRETRAIN="${NO_PRETRAIN:-$((1-USE_PRETRAIN))}"
NO_DW_PARALLEL="${NO_DW_PARALLEL:-0}"
CONCATENATION="${CONCATENATION:-0}"
AMP="${AMP:-0}"
NO_AUGMENTATION="${NO_AUGMENTATION:-0}"
MERGE_INSTANCE_MASKS="${MERGE_INSTANCE_MASKS:-0}"
CHECKPOINT="${CHECKPOINT:-}"
OVERRIDE_FLAGS=()
case "${NO_PRETRAIN}" in
  0) ;;
  1) OVERRIDE_FLAGS+=(--no_pretrain) ;;
  *) echo "[ERROR] NO_PRETRAIN must be 0 or 1" >&2; exit 2 ;;
esac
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
case "${AMP}" in
  0) ;;
  1) OVERRIDE_FLAGS+=(--amp) ;;
  *) echo "[ERROR] AMP must be 0 or 1" >&2; exit 2 ;;
esac
case "${NO_AUGMENTATION}" in
  0) ;;
  1) OVERRIDE_FLAGS+=(--no_augmentation) ;;
  *) echo "[ERROR] NO_AUGMENTATION must be 0 or 1" >&2; exit 2 ;;
esac
if [[ -n "${CHECKPOINT}" ]]; then OVERRIDE_FLAGS+=(--checkpoint "${CHECKPOINT}"); fi

PARAM_NAMES=(
  USE_PRETRAIN
  NO_PRETRAIN NO_DW_PARALLEL CONCATENATION AMP NO_AUGMENTATION MERGE_INSTANCE_MASKS CHECKPOINT
  MODEL_TRACE
  DYSAMPLE_ENABLED POINTREND_ENABLED
  CONDA_BASE CONDA_ENV_PREFIX PYTHON_BIN PYTHONNOUSERSITE
  PROJECT_DIR CUDA_VISIBLE_DEVICES
  DATASET TS RAND RUN_ID RUN_DIR
  LOG_DIR LOG_FILE PID_FILE DATASET_NAME IMG_SIZE BATCH_SIZE
  VAL_BATCH_SIZE MAX_EPOCHS BASE_LR WEIGHT_DECAY CLIP
  THRESHOLD SCHEDULER MIN_LR NUM_WORKERS DETERMINISTIC
  SEED VALIDATE_EVERY MAX_TRAIN_BATCHES MAX_VALID_CASES DEVICE
  ENCODER EXPANSION_FACTOR LGAG_KS ACTIVATION_MSCB SUPERVISION
  DATA_ROOT OUTPUT_DIR PRETRAINED_DIR RUN_PURPOSE KERNEL_SIZES_DISPLAY
  N_GPU MULTI_SCALE
)
{
  echo "[INFO] parameters:"
  for name in "${PARAM_NAMES[@]}"; do
    printf '[INFO] %-24s=%s\n' "$name" "${!name}"
  done
  echo "---------------------------ready to train---------------------------------"
} | tee -a "${LOG_FILE}"

# 单个多行后台命令：nohup防终端断开，env RUN_ID供stop脚本核验，python -u关闭解释器缓冲。
# stdout追加日志、stderr并入stdout、stdin断开；没有传scale_rates且train_busi.py会强制禁用多尺度。
nohup env RUN_ID="${RUN_ID}" "${PYTHON_BIN}" -u train_busi.py \
  --data_root "${DATA_ROOT}" \
  --dataset_name "${DATASET_NAME}" \
  --output_dir "${OUTPUT_DIR}" \
  --run_dir "${RUN_DIR}" \
  --run_name "${RUN_ID}" \
  --encoder "${ENCODER}" \
  --kernel_sizes "${KERNEL_SIZES[@]}" \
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
  --num_workers "${NUM_WORKERS}" \
  --n_gpu "${N_GPU}" \
  --seed "${SEED}" \
  --deterministic "${DETERMINISTIC}" \
  --validate_every "${VALIDATE_EVERY}" \
  --threshold "${THRESHOLD}" \
  --max_train_batches "${MAX_TRAIN_BATCHES}" \
  --max_valid_cases "${MAX_VALID_CASES}" \
  --device "${DEVICE}" \
  --merge_instance_masks "${MERGE_INSTANCE_MASKS}" \
  "${OVERRIDE_FLAGS[@]}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &

# 保存后台PID；停止脚本会同时核对PID文件和RUN_ID环境，降低PID复用误杀风险。
PID=$!

echo "${PID}" > "${PID_FILE}"

echo "[INFO] PID=${PID}"
echo "[INFO] PID_FILE=${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] RUN_OUTPUT=${RUN_DIR}"
