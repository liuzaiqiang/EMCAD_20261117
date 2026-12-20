#!/usr/bin/env bash
# bash sh/experiment.sh train synapse 2222 3407
# bash sh/experiment.sh test synapse /path/to/best.pth
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ $# -ge 3 ]] || { echo 'usage: train DATASET SEED... | test DATASET FILE.pth' >&2; exit 2; }
action=$1
task=${2,,}
shift 2
case "$task" in
  synapse|acdc|busi|isic|polyp|cell) ;;
  *) echo "Unknown dataset group: $task" >&2; exit 2 ;;
esac
if [[ "$action" == test ]]; then
  [[ $# == 1 && "$1" == *.pth && -f "$1" ]] || { echo 'Expected one .pth file' >&2; exit 2; }
  export CKPT="$(realpath "$1")"
  unset MECHANISM_ENABLED MECHANISM_STRENGTH
  exec bash "sh/start_test_${task}.sh"
fi
[[ "$action" == train ]] || { echo 'Expected train or test' >&2; exit 2; }
export DYSAMPLE_ENABLED="${DYSAMPLE_ENABLED-1}"
export POINTREND_ENABLED="${POINTREND_ENABLED-1}"
export MECHANISM_ENABLED="${MECHANISM_ENABLED-0}" # RCPS
for flag in "$DYSAMPLE_ENABLED" "$POINTREND_ENABLED" "$MECHANISM_ENABLED"; do
  [[ "$flag" == 0 || "$flag" == 1 ]] || { echo 'Flags must be 0 or 1' >&2; exit 2; }
done
if [[ "$MECHANISM_ENABLED" == 1 && "$POINTREND_ENABLED" != 1 ]]; then
  echo "MECHANISM_ENABLED=1 requires POINTREND_ENABLED=1" >&2
  exit 2
fi
for seed in "$@"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; exit 2; }
done
mkdir -p logs
log="logs/RCPS_${task}_D${DYSAMPLE_ENABLED}P${POINTREND_ENABLED}M${MECHANISM_ENABLED}_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup bash sh/run_seed_queue.sh "$task" "$@" >"$log" 2>&1 </dev/null &
echo "Queue PID=$! log=$PWD/$log"
