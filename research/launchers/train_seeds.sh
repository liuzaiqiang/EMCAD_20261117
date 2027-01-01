#!/usr/bin/env bash
# Run the checked-out EMCAD branch's existing sequential seed queue.
set -euo pipefail

usage() {
  printf '%s\n' 'Usage: bash train_seeds.sh {synapse|acdc|polyp|isic|busi|cell} [SEED ...]' \
    'Optional: EMCAD_PROJECT_DIR=/path/to/checkout EMCAD_CONFIG=/path/to/train.env' \
    'Set SEEDS="2222 3407 5678" to use a configured list when omitting positional seeds.'
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi
emcad_family="${1:-}"
case "$emcad_family" in
  synapse|acdc|polyp|isic|busi|cell) shift ;;
  *) usage >&2; exit 2 ;;
esac

if [[ -n "${EMCAD_CONFIG:-}" ]]; then
  config="$EMCAD_CONFIG"
  [[ "$config" == /* || "$config" == [a-zA-Z]:/* ]] || config="$PWD/$config"
  [[ -f "$config" ]] || { printf 'Config file not found: %s\n' "$config" >&2; exit 2; }
  set -a
  source "$config"
  set +a
fi

if (( $# == 0 )); then
  read -r -a seeds <<< "${SEEDS:-}"
  set -- "${seeds[@]}"
fi
if (( $# == 0 )); then
  usage >&2
  exit 2
fi

checkout="$(cd -- "${EMCAD_PROJECT_DIR:-$PWD}" && pwd -P)"
if [[ ! -f "$checkout/sh/run_seed_queue.sh" || ! -f "$checkout/sh/research_options.sh" ]]; then
  printf 'Select a 270101 research checkout with EMCAD_PROJECT_DIR: %s\n' "$checkout" >&2
  exit 2
fi

cd -- "$checkout"
# The queue owns wait/exit propagation. Its individual launchers should return the child PID.
export WAIT_FOR_TRAIN=0
exec bash sh/run_seed_queue.sh "$emcad_family" "$@"
