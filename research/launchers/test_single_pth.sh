#!/usr/bin/env bash
# Submit exactly one checkpoint to the checked-out branch's native test launcher.
set -euo pipefail

usage() {
  printf '%s\n' 'Usage: bash test_single_pth.sh {synapse|acdc|polyp|isic|busi|cell} [/path/to/weights.pth]' \
    'Optional: EMCAD_PROJECT_DIR=/path/to/checkout EMCAD_CONFIG=/path/to/test.env' \
    'Set CKPT if the checkpoint is omitted from the positional arguments.'
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi
emcad_family="${1:-}"
case "$emcad_family" in
  synapse|acdc|polyp|isic|busi|cell) ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# > 2 )); then
  usage >&2
  exit 2
fi
checkpoint_arg="${2:-}"

if [[ -n "${EMCAD_CONFIG:-}" ]]; then
  config="$EMCAD_CONFIG"
  [[ "$config" == /* || "$config" == [a-zA-Z]:/* ]] || config="$PWD/$config"
  [[ -f "$config" ]] || { printf 'Config file not found: %s\n' "$config" >&2; exit 2; }
  set -a
  source "$config"
  set +a
fi

checkpoint="${checkpoint_arg:-${CKPT:-}}"
if [[ "${checkpoint,,}" != *.pth || ! -f "$checkpoint" ]]; then
  printf 'Provide one existing .pth file: %s\n' "$checkpoint" >&2
  exit 2
fi
checkpoint_dir="$(cd -- "$(dirname -- "$checkpoint")" && pwd -P)"
export CKPT="$checkpoint_dir/$(basename -- "$checkpoint")"

checkout="$(cd -- "${EMCAD_PROJECT_DIR:-$PWD}" && pwd -P)"
if [[ ! -f "$checkout/sh/start_test_$emcad_family.sh" || ! -f "$checkout/sh/research_options.sh" ]]; then
  printf 'Select a 270101 research checkout with EMCAD_PROJECT_DIR: %s\n' "$checkout" >&2
  exit 2
fi

cd -- "$checkout"
exec bash "sh/start_test_$emcad_family.sh"
