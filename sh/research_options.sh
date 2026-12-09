#!/usr/bin/env bash
# 统一开关 module1=syxgjz，module2=bjyzhf；旧名称兼容：syxgjz=双源相关校准；bjyzhf=边界一致恢复。默认两者关闭。
research_prepare_train() {
  # 新开关优先；旧开关兼容，同时指定且不同则拒绝。
  if [[ -n "${module1:-}" && -n "${syxgjz:-}" && "${module1}" != "${syxgjz}" ]]; then echo "[ERROR] module1 conflicts with syxgjz" >&2; exit 2; fi
  if [[ -n "${module2:-}" && -n "${bjyzhf:-}" && "${module2}" != "${bjyzhf}" ]]; then echo "[ERROR] module2 conflicts with bjyzhf" >&2; exit 2; fi
  module1="${module1:-${syxgjz:-0}}"
  module2="${module2:-${bjyzhf:-0}}"
  syxgjz_stages="${syxgjz_stages:-1,2,3}"
  syxgjz_gain="${syxgjz_gain:-0.1}"
  syxgjz_window="${syxgjz_window:-3}"
  syxgjz_eps="${syxgjz_eps:-1e-4}"
  bjyzhf_stages="${bjyzhf_stages:-1,2}"
  bjyzhf_gain="${bjyzhf_gain:-0.1}"
  bjyzhf_window="${bjyzhf_window:-3}"
  bjyzhf_eps="${bjyzhf_eps:-1e-4}"
  RESEARCH_NAMES=(module1 module2 syxgjz_stages syxgjz_gain syxgjz_window syxgjz_eps bjyzhf_stages bjyzhf_gain bjyzhf_window bjyzhf_eps)
  RESEARCH_ARGS=()
  local name
  for name in module1 module2; do
    [[ "${!name}" =~ ^[01]$ ]] || { echo "[ERROR] $name must be 0 or 1" >&2; exit 2; }
  done
  for name in "${RESEARCH_NAMES[@]}"; do
    RESEARCH_ARGS+=("--$name" "${!name}")
  done
  case "${module1}${module2}" in
    00) RESEARCH_TAG=baseline ;;
    10) RESEARCH_TAG=module_a_syxgjz ;;
    01) RESEARCH_TAG=module_b_bjyzhf ;;
    11) RESEARCH_TAG=module_ab_syxgjz_bjyzhf ;;
  esac
  RESEARCH_OUTPUT_DIR="${OUTPUT_DIR}/${RESEARCH_TAG}"
}
research_prepare_test() {
  # 新开关优先；旧开关兼容，同时指定且不同则拒绝。
  if [[ -n "${module1:-}" && -n "${syxgjz:-}" && "${module1}" != "${syxgjz}" ]]; then echo "[ERROR] module1 conflicts with syxgjz" >&2; exit 2; fi
  if [[ -n "${module2:-}" && -n "${bjyzhf:-}" && "${module2}" != "${bjyzhf}" ]]; then echo "[ERROR] module2 conflicts with bjyzhf" >&2; exit 2; fi
  module1="${module1:-${syxgjz:-}}"
  module2="${module2:-${bjyzhf:-}}"
  RESEARCH_NAMES=(module1 module2 syxgjz_stages syxgjz_gain syxgjz_window syxgjz_eps bjyzhf_stages bjyzhf_gain bjyzhf_window bjyzhf_eps)
  RESEARCH_ARGS=()
  RESEARCH_TAG=checkpoint_auto
  local name value
  for name in "${RESEARCH_NAMES[@]}"; do
    value="${!name-}"
    if [[ -n "$value" ]]; then
      if [[ "$name" == "module1" || "$name" == "module2" ]]; then
        [[ "$value" =~ ^[01]$ ]] || { echo "[ERROR] $name must be 0 or 1" >&2; exit 2; }
      fi
      RESEARCH_ARGS+=("--$name" "$value")
    else
      printf -v "$name" '%s' auto
    fi
  done
}
