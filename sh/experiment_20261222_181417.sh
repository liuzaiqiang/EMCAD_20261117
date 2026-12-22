#!/usr/bin/env bash
set -euo pipefail
fail() { echo "$*" >&2; exit 2; }
# Accept a complete invocation through command-scoped environment variables.
if (( $# == 0 )); then
  [[ -n ${DATASET_NAME:-} ]] || fail 'Set DATASET_NAME'
  case "${ACTION:-}" in
    train)
      [[ ${SEEDS:-} != *$'\n'* ]] || fail 'Use a single line for SEEDS'
      read -r -a seeds <<< "${SEEDS:-}"
      (( ${#seeds[@]} > 0 )) || fail 'Set SEEDS to space-separated integers'
      set -- train "$DATASET_NAME" "${seeds[@]}"
      ;;
    test)
      [[ -n ${CKPT:-} ]] || fail 'Set CKPT to one .pth file'
      set -- test "$DATASET_NAME" "$CKPT"
      ;;
    *) fail 'Set ACTION=train or ACTION=test' ;;
  esac
  unset ACTION DATASET_NAME SEEDS
fi
(( $# >= 3 )) || fail 'Usage: train DATASET SEED... | test DATASET FILE.pth'
action=$1
dataset=${2,,}
shift 2
export CUDA_DEVICE="${CUDA_DEVICE:-0}"
case "$dataset" in
  synapse|acdc) task=$dataset ;;
  colondb) task=polyp; export DATASET_NAME=ColonDB ;;
  clinicdb) task=polyp; export DATASET_NAME=ClinicDB ;;
  kvasir) task=polyp; export DATASET_NAME=Kvasir ;;
  etis) task=polyp; export DATASET_NAME=ETIS ;;
  bkai) task=polyp; export DATASET_NAME=BKAI ;;
  busi) task=busi; export DATASET_NAME=BUSI ;;
  isic2017|isic2018) task=isic; export DATASET_NAME="${dataset^^}" ;;
  dsb18|em) task=cell; export DATASET_NAME="${dataset^^}" ;;
  *) fail "Unknown dataset: $dataset" ;;
esac
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ $action == test ]]; then
  [[ $# == 1 && $1 == *.pth && -f $1 ]] || fail 'Pass one existing .pth file'
  CKPT=$(realpath -- "$1")
  export CKPT
  [[ -f $(dirname "$CKPT")/config.json ]] || fail 'Keep the matching config.json beside the checkpoint'
  unset MECHANISM_ENABLED MECHANISM_STRENGTH TRAIN_CONFIG
  cd "$root"
  exec bash "sh/start_test_${task}.sh"
fi
[[ $action == train ]] || fail 'Expected train or test'
export DYSAMPLE_ENABLED="${DYSAMPLE_ENABLED-1}"
export POINTREND_ENABLED="${POINTREND_ENABLED-1}"
export MECHANISM_ENABLED="${MECHANISM_ENABLED-1}"
for flag in "$DYSAMPLE_ENABLED" "$POINTREND_ENABLED" "$MECHANISM_ENABLED"; do
  [[ $flag == 0 || $flag == 1 ]] || fail 'Expected 0 or 1 for each switch'
done
if [[ $MECHANISM_ENABLED == 1 ]]; then
  export MECHANISM_STRENGTH="${MECHANISM_STRENGTH-0.2}"
  [[ $MECHANISM_STRENGTH =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$ ]] || fail 'Invalid strength'
  LC_ALL=C awk -v a="$MECHANISM_STRENGTH" 'BEGIN {exit !(a+0 > 0 && a+0 <= 1)}' || fail 'Expected strength in (0,1]'
  [[ ${SUPERVISION:-} != last_layer ]] || fail "APDS requires multi-head supervision"
fi
for seed in "$@"; do
  [[ $seed =~ ^[0-9]{1,10}$ ]] && (( 10#$seed <= 4294967295 )) || fail "Invalid seed: $seed"
done
cd "$root"
mkdir -p logs
export RUN_PURPOSE="${RUN_PURPOSE:-APDS_${dataset}_M${MECHANISM_ENABLED}}"
log="logs/APDS_${dataset}_M${MECHANISM_ENABLED}_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup bash sh/run_seed_queue.sh "$task" "$@" >"$log" 2>&1 </dev/null &
echo "Queue PID=$! log=$PWD/$log"
