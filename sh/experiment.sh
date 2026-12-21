#!/usr/bin/env bash
set -euo pipefail
# Run in repo root or from any cwd; checkpoint paths relative to caller are accepted.
[[ $# -ge 3 ]] || { echo 'usage: train DATASET SEED... | test DATASET FILE.pth' >&2; exit 2; }
action=$1
dataset=${2,,}
shift 2
if [[ "$action" == test ]]; then
  [[ $# == 1 && "$1" == *.pth && -f "$1" ]] || { echo 'Expected one existing .pth file' >&2; exit 2; }
  export CKPT="$(realpath "$1")"
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
case "$dataset" in
 synapse|acdc) task=$dataset ;;
 busi) task=busi; export DATASET_NAME=BUSI ;;
 isic2017) task=isic; export DATASET_NAME=ISIC2017 ;;
 isic2018) task=isic; export DATASET_NAME=ISIC2018 ;;
 clinicdb) task=polyp; export DATASET_NAME=ClinicDB ;;
 colondb) task=polyp; export DATASET_NAME=ColonDB ;;
 kvasir) task=polyp; export DATASET_NAME=Kvasir ;;
 etis) task=polyp; export DATASET_NAME=ETIS ;;
 bkai) task=polyp; export DATASET_NAME=BKAI ;;
 dsb18) task=cell; export DATASET_NAME=DSB18 ;;
 em) task=cell; export DATASET_NAME=EM ;;
 polyp|isic|cell) task=$dataset ;; # advanced: export actual DATASET_NAME
 *) echo "Unknown dataset: $dataset" >&2; exit 2 ;;
esac
if [[ "$action" == test ]]; then
  unset MECHANISM_ENABLED MECHANISM_STRENGTH
  exec bash "sh/start_test_${task}.sh"
fi
[[ "$action" == train ]] || { echo 'Expected train or test' >&2; exit 2; }
export DYSAMPLE_ENABLED="${DYSAMPLE_ENABLED-1}"
export POINTREND_ENABLED="${POINTREND_ENABLED-1}"
export MECHANISM_ENABLED="${MECHANISM_ENABLED-0}"
for flag in "$DYSAMPLE_ENABLED" "$POINTREND_ENABLED" "$MECHANISM_ENABLED"; do
  [[ "$flag" == 0 || "$flag" == 1 ]] || { echo 'Flags must be 0 or 1' >&2; exit 2; }
done
if [[ "$MECHANISM_ENABLED" == 1 ]]; then
  export MECHANISM_STRENGTH="${MECHANISM_STRENGTH-0.15}"
fi
for seed in "$@"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; exit 2; }
done
mkdir -p logs
log="logs/CGAO_${dataset}_D${DYSAMPLE_ENABLED}P${POINTREND_ENABLED}M${MECHANISM_ENABLED}_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup bash sh/run_seed_queue.sh "$task" "$@" >"$log" 2>&1 </dev/null &
echo "Queue PID=$! log=$PWD/$log"
