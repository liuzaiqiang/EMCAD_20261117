#!/usr/bin/env bash
# 统一开关 module1=jbtjjz，module2=bjyzhf；旧名称兼容：jbtjjz=局部统计校准；bjyzhf=边界一致恢复。默认两者关闭。
research_prepare_train() {
  # 新开关优先；旧开关兼容，同时指定且不同则拒绝。
  if [[ -n "${module1:-}" && -n "${jbtjjz:-}" && "${module1}" != "${jbtjjz}" ]]; then echo "[ERROR] module1 conflicts with jbtjjz" >&2; exit 2; fi
  if [[ -n "${module2:-}" && -n "${bjyzhf:-}" && "${module2}" != "${bjyzhf}" ]]; then echo "[ERROR] module2 conflicts with bjyzhf" >&2; exit 2; fi
  module1="${module1:-${jbtjjz:-0}}"
  module2="${module2:-${bjyzhf:-0}}"
  jbtjjz_stages="${jbtjjz_stages:-1,2,3}"
  jbtjjz_gain="${jbtjjz_gain:-0.1}"
  jbtjjz_window="${jbtjjz_window:-3}"
  jbtjjz_eps="${jbtjjz_eps:-1e-4}"
  bjyzhf_stages="${bjyzhf_stages:-1,2}"
  bjyzhf_gain="${bjyzhf_gain:-0.1}"
  bjyzhf_window="${bjyzhf_window:-3}"
  bjyzhf_eps="${bjyzhf_eps:-1e-4}"
  RESEARCH_NAMES=(module1 module2 jbtjjz_stages jbtjjz_gain jbtjjz_window jbtjjz_eps bjyzhf_stages bjyzhf_gain bjyzhf_window bjyzhf_eps)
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
    10) RESEARCH_TAG=module_a_jbtjjz ;;
    01) RESEARCH_TAG=module_b_bjyzhf ;;
    11) RESEARCH_TAG=module_ab_jbtjjz_bjyzhf ;;
  esac
  RESEARCH_OUTPUT_DIR="${OUTPUT_DIR}/${RESEARCH_TAG}"
}
research_prepare_test() {
  # 新开关优先；旧开关兼容，同时指定且不同则拒绝。
  if [[ -n "${module1:-}" && -n "${jbtjjz:-}" && "${module1}" != "${jbtjjz}" ]]; then echo "[ERROR] module1 conflicts with jbtjjz" >&2; exit 2; fi
  if [[ -n "${module2:-}" && -n "${bjyzhf:-}" && "${module2}" != "${bjyzhf}" ]]; then echo "[ERROR] module2 conflicts with bjyzhf" >&2; exit 2; fi
  module1="${module1:-${jbtjjz:-}}"
  module2="${module2:-${bjyzhf:-}}"
  RESEARCH_NAMES=(module1 module2 jbtjjz_stages jbtjjz_gain jbtjjz_window jbtjjz_eps bjyzhf_stages bjyzhf_gain bjyzhf_window bjyzhf_eps)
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
