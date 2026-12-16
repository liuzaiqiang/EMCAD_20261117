#!/usr/bin/env bash
# 使用 Bash 解释器；本脚本依赖 pipefail、BASH_SOURCE 和参数展开等 Bash 行为。

# -e 遇到未处理的非零退出码即停止，-u 拒绝未定义变量，pipefail 让管道任一环节失败都算失败。
set -euo pipefail

# 1 records the first actual forward pass in each phase; 0 disables layer tracing.
export MODEL_TRACE="${MODEL_TRACE:-1}"






# 本次实验要验证的目的；也可在启动命令前用 RUN_PURPOSE=... 覆盖。
RUN_PURPOSE="${RUN_PURPOSE:-原始 EMCAD 基线 Synapse 数据集验证}"


# 默认使用 GPU 0；连续队列也可通过 CUDA_DEVICE 覆盖，供启动器之间统一选卡。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"


# Synapse 动态前 N：0 使用原有 best.pth 保存；1 计算入榜轮次的完整指标。
SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-6}"
SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-84.10}"
# 兼容此分支过去不保存末轮权重的默认行为；设为1时独立于Top-N保存末轮。
SAVE_LAST="${SAVE_LAST:-0}"
[[ "${SAVE_LAST}" =~ ^[01]$ ]] || { echo "[ERROR] SAVE_LAST must be 0 or 1" >&2; exit 2; }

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


PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"


cd "${PROJECT_DIR}"


# 单卡队列默认 n_gpu=1；确定性模式沿用 train_synapse.py 原来的默认值 1。
N_GPU="${N_GPU:-1}"
#windows环境下运行时，设置为0（0 表示由主进程加载数据，最稳定）;linux环境下运行时，设置为8。
NUM_WORKERS="${NUM_WORKERS:-8}"

SEED="${SEED:-2222}"
MAX_EPOCHS="${MAX_EPOCHS:-300}"
DATASET="Synapse"
NUM_CLASSES="${NUM_CLASSES:-9}"
ROOT_PATH="${ROOT_PATH:-${PROJECT_DIR}/../../../../data/Synapse/train_npz}"
VOLUME_PATH="${VOLUME_PATH:-${PROJECT_DIR}/../../../../data/Synapse/test_vol_h5}"
LIST_DIR="${LIST_DIR:-${PROJECT_DIR}/../../../../data/Synapse/lists/lists_Synapse}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/model_pth}"
IMG_SIZE="${IMG_SIZE:-224}"
BATCH_SIZE="${BATCH_SIZE:-16}"
SUPERVISION="${SUPERVISION:-mutation}"
BASE_LR="${BASE_LR:-1e-4}"

# 编码器是特征提取网络的结构名称；默认 PVTv2-B2 与 train_synapse.py 原有默认值一致。
# 可在启动队列前写 ENCODER=pvt_v2_b0 或 ENCODER=resnet34 来切换整个队列的结构。
# 仅填写 lib/networks.py 实现的名称，避免该文件对未知名称静默回退到 B2。
ENCODER="${ENCODER:-pvt_v2_b2}"
# networks.py 对未知名称会回退到 B2，却保留原名称；启动前拦截拼写错误，保证目录名与实际结构一致。
case "${ENCODER}" in
  pvt_v2_b0|pvt_v2_b1|pvt_v2_b2|pvt_v2_b3|pvt_v2_b4|pvt_v2_b5|resnet18|resnet34|resnet50|resnet101|resnet152) ;;
  *) echo "[ERROR] Unsupported ENCODER: ${ENCODER}" >&2; exit 1 ;;
esac
# 1 表示加载编码器预训练权重，0 表示随机初始化；结构选择与权重选择是两件事。
# PVTv2 权重从 PRETRAINED_DIR/<ENCODER>.pth 读取；ResNet 由其实现使用 PyTorch 缓存/下载。
USE_PRETRAIN="${USE_PRETRAIN:-1}"
PRETRAINED_DIR="${PRETRAINED_DIR:-${PROJECT_DIR}/../../../../pretrained_pth/pvt}"
# EMCAD 解码器的主要结构参数；这里显式传给 Python，避免以后 Python 默认值改动造成实验漂移。
EXPANSION_FACTOR="${EXPANSION_FACTOR:-2}"
#MSDC 的三个深度卷积核；数组展开后对应 --kernel_sizes 1 3 5。
KERNEL_SIZES="${KERNEL_SIZES:-1 3 5}"
read -r -a KERNEL_SIZES_ARRAY <<< "${KERNEL_SIZES}"
(( ${#KERNEL_SIZES_ARRAY[@]} > 0 )) || { echo "[ERROR] KERNEL_SIZES must not be empty" >&2; exit 2; }
# 普通字符串供参数清单打印完整数组；Bash 对数组执行 ${!name} 时只会打印首项。
KERNEL_SIZES_DISPLAY="${KERNEL_SIZES_ARRAY[*]}"

LGAG_KS="${LGAG_KS:-3}"

ACTIVATION_MSCB="${ACTIVATION_MSCB:-relu6}"


DETERMINISTIC="${DETERMINISTIC:-1}"
# 0 为默认的并行深度卷积与多尺度相加；1 分别启用串行深度卷积/通道拼接。
NO_DW_PARALLEL="${NO_DW_PARALLEL:-0}"

CONCATENATION="${CONCATENATION:-0}"

# Python的布尔开关必须按是否出现来传递，不能传 --no_pretrain 0 这种字符串。
ARCH_FLAGS=()
case "${USE_PRETRAIN}" in
  0) ARCH_FLAGS+=(--no_pretrain) ;;
  1) ;;
  *) echo "[ERROR] USE_PRETRAIN must be 0 or 1" >&2; exit 1 ;;
esac
if [[ -z "${RESUME_FROM:-}" && "${USE_PRETRAIN}" == "1" && "${ENCODER}" == pvt_v2_* ]]; then
  test -f "${PRETRAINED_DIR}/${ENCODER}.pth" || {
    echo "[ERROR] pretrained model not found: ${PRETRAINED_DIR}/${ENCODER}.pth" >&2
    exit 1
  }
fi
case "${NO_DW_PARALLEL}" in
  0) ;;
  1) ARCH_FLAGS+=(--no_dw_parallel) ;;
  *) echo "[ERROR] NO_DW_PARALLEL must be 0 or 1" >&2; exit 1 ;;
esac
case "${CONCATENATION}" in
  0) ;;
  1) ARCH_FLAGS+=(--concatenation) ;;
  *) echo "[ERROR] CONCATENATION must be 0 or 1" >&2; exit 1 ;;
esac


for path in "${ROOT_PATH}" "${VOLUME_PATH}" "${LIST_DIR}"; do
  test -d "${path}" || { echo "[ERROR] Synapse data directory not found: ${path}" >&2; exit 1; }
done
for split in train test_vol; do
  test -s "${LIST_DIR}/${split}.txt" || { echo "[ERROR] missing or empty list: ${LIST_DIR}/${split}.txt" >&2; exit 1; }
done

RAND="$(head -c 6 /dev/urandom | od -An -tx1 | tr -d ' \n')"
TS="$(date +%F_%H%M%S)"
RUN_ID="train_${DATASET}_${TS}_gpu${CUDA_VISIBLE_DEVICES}_SEED${SEED}_RAND${RAND}"





case "${SYNAPSE_TOPK_ENABLED}" in
  0|1) ;;
  *) echo "[ERROR] SYNAPSE_TOPK_ENABLED must be 0 or 1"; exit 1 ;;
esac
[[ "${SYNAPSE_TOPK_ENABLED}" == 0 || "${SYNAPSE_TOPK_SIZE}" =~ ^[1-9][0-9]*$ ]] || {
  echo "[ERROR] SYNAPSE_TOPK_SIZE must be a positive integer"; exit 1;
}


source "${PROJECT_DIR}/sh/ddxx_options.sh"
ddxx_options train
test -f "${PROJECT_DIR}/train_synapse.py" || { echo "[ERROR] Missing Python entry" >&2; exit 2; }
"${PYTHON_BIN}" -m lib.ddxx_options "${DDXX_ARGS[@]}"
RUN_DIR="$("${PYTHON_BIN}" -m lib.experiment_paths \
  "${DDXX_OUTPUT_DIR}" "${DATASET}" "${DATASET}" "${ENCODER}" "${IMG_SIZE}" \
  "${BATCH_SIZE}" "${MAX_EPOCHS}" "${SUPERVISION}" "${BASE_LR}" "${EXPANSION_FACTOR}" \
  "${LGAG_KS}" "${ACTIVATION_MSCB}" "${SEED}" "${KERNEL_SIZES_ARRAY[@]}")"
# 与261114_topN_nrgz_mjzsy_CEPA一致：完整训练日志集中在项目根目录logs下。
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_${DATASET}_encoder_${ENCODER}_imgSize_${IMG_SIZE}_supervision_${SUPERVISION}_bs_${BATCH_SIZE}_seed_${SEED}_lr_${BASE_LR}_maxepo_${MAX_EPOCHS}_ts_${TS}_RAND_${RAND}.log"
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
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
EXTRA_ARGS+=(--weight_decay "${WEIGHT_DECAY}")
CE_WEIGHT="${CE_WEIGHT:-0.3}"
EXTRA_ARGS+=(--ce_weight "${CE_WEIGHT}")
DICE_WEIGHT="${DICE_WEIGHT:-0.7}"
EXTRA_ARGS+=(--dice_weight "${DICE_WEIGHT}")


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
Z_SPACING="${Z_SPACING:-1}"
EXTRA_ARGS+=(--z_spacing "${Z_SPACING}")

VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-}"
if [[ -n "${VAL_NUM_WORKERS}" ]]; then EXTRA_ARGS+=(--val_num_workers "${VAL_NUM_WORKERS}"); fi

DICE_SMOOTH="${DICE_SMOOTH:-1e-5}"
EXTRA_ARGS+=(--dice_smooth "${DICE_SMOOTH}")

PIN_MEMORY="${PIN_MEMORY:-1}"
EXTRA_ARGS+=(--pin_memory "${PIN_MEMORY}")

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
  VAL_NUM_WORKERS
  ADAM_BETA1 ADAM_BETA2 ADAM_EPS USE_AUGMENTATION ROT_FLIP_PROB ROTATE_PROB ROTATION_LIMIT Z_SPACING
  WEIGHT_DECAY CE_WEIGHT DICE_WEIGHT

  MODEL_TRACE
  CONDA_BASE CONDA_ENV_PREFIX PYTHON_BIN PYTHONNOUSERSITE
  PROJECT_DIR CUDA_VISIBLE_DEVICES
  DATASET TS RAND RUN_ID RUN_DIR
  LOG_DIR LOG_FILE PID_FILE SEED MAX_EPOCHS IMG_SIZE
  BATCH_SIZE SUPERVISION BASE_LR ENCODER USE_PRETRAIN
  PRETRAINED_DIR EXPANSION_FACTOR KERNEL_SIZES_DISPLAY LGAG_KS ACTIVATION_MSCB
  N_GPU DETERMINISTIC NO_DW_PARALLEL CONCATENATION NUM_WORKERS
  SYNAPSE_TOPK_ENABLED SYNAPSE_TOPK_SIZE SYNAPSE_TOPK_DICE_THRESHOLD SAVE_LAST RUN_PURPOSE NUM_CLASSES
  ROOT_PATH VOLUME_PATH LIST_DIR OUTPUT_DIR
)

{
  echo "[INFO] parameters:"
  for name in "${PARAM_NAMES[@]}"; do
    printf '[INFO] %-24s=%s\n' "$name" "${!name}"
  done
  echo "---------------------------ready to run---------------------------------"
} | tee -a "${LOG_FILE}"


# 启动命令块：nohup使进程忽略终端挂断信号；env把RUN_ID写入子进程环境，停止脚本会读取它防止PID复用误杀。  >> 追加标准输出，2>&1把标准错误并入同一日志，< /dev/null断开标准输入
# 参数列表和日志重定向必须属于同一条 shell 命令；最后一个参数行用反斜杠续接重定向行，
# 这样 $! 才会记录真正运行 Python 训练的后台进程，且 stdout/stderr 会进入本次训练日志。
nohup env RUN_ID="${RUN_ID}" "${PYTHON_BIN}" -u train_synapse.py \
  --dataset "${DATASET}" \
  --num_classes "${NUM_CLASSES}" \
  --root_path "${ROOT_PATH}" \
  --volume_path "${VOLUME_PATH}" \
  --list_dir "${LIST_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --run_dir "${RUN_DIR}" \
  --img_size "${IMG_SIZE}" \
  --batch_size "${BATCH_SIZE}" \
  --max_epochs "${MAX_EPOCHS}" \
  --base_lr "${BASE_LR}" \
  --seed "${SEED}" \
  --encoder "${ENCODER}" \
  --pretrained_dir "${PRETRAINED_DIR}" \
  --expansion_factor "${EXPANSION_FACTOR}" \
  --kernel_sizes "${KERNEL_SIZES_ARRAY[@]}" \
  --lgag_ks "${LGAG_KS}" \
  --activation_mscb "${ACTIVATION_MSCB}" \
  "${ARCH_FLAGS[@]}" \
  --supervision "${SUPERVISION}" \
  --num_workers "${NUM_WORKERS}" \
  --n_gpu "${N_GPU}" \
  --deterministic "${DETERMINISTIC}" \
  --synapse_topk_enabled "${SYNAPSE_TOPK_ENABLED}" \
  --synapse_topk_size "${SYNAPSE_TOPK_SIZE}" \
  --synapse_topk_dice_threshold "${SYNAPSE_TOPK_DICE_THRESHOLD}" \
  --save_last "${SAVE_LAST}" \
  "${DDXX_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  >> "${LOG_FILE}" 2>&1 < /dev/null &


PID=$!
echo "[INFO] PID=${PID}"
echo "${PID}" > "${PID_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}"
echo "[INFO] RUN_OUTPUT=${RUN_DIR}"
