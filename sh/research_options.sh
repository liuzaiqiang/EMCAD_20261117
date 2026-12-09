#!/usr/bin/env bash
# 统一开关 module1=dpyytj，module2=dsccxf；旧名称兼容：dpyytj=低频语义调节；dsccxf=多尺度残差修复。默认两者关闭。
research_prepare_train() {
  # 新开关优先；旧开关兼容，同时指定且不同则拒绝。
  if [[ -n "${module1:-}" && -n "${dpyytj:-}" && "${module1}" != "${dpyytj}" ]]; then echo "[ERROR] module1 conflicts with dpyytj" >&2; exit 2; fi
  if [[ -n "${module2:-}" && -n "${dsccxf:-}" && "${module2}" != "${dsccxf}" ]]; then echo "[ERROR] module2 conflicts with dsccxf" >&2; exit 2; fi
  module1="${module1:-${dpyytj:-0}}"
  module2="${module2:-${dsccxf:-0}}"
  dpyytj_stages="${dpyytj_stages:-1,2,3}"
  dpyytj_gain="${dpyytj_gain:-0.1}"
  dpyytj_window="${dpyytj_window:-3}"
  dpyytj_eps="${dpyytj_eps:-1e-4}"
  dsccxf_stages="${dsccxf_stages:-1,2}"
  dsccxf_gain="${dsccxf_gain:-0.1}"
  dsccxf_window="${dsccxf_window:-3}"
  dsccxf_eps="${dsccxf_eps:-1e-4}"
  RESEARCH_NAMES=(module1 module2 dpyytj_stages dpyytj_gain dpyytj_window dpyytj_eps dsccxf_stages dsccxf_gain dsccxf_window dsccxf_eps)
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
    10) RESEARCH_TAG=module_a_dpyytj ;;
    01) RESEARCH_TAG=module_b_dsccxf ;;
    11) RESEARCH_TAG=module_ab_dpyytj_dsccxf ;;
  esac
  RESEARCH_OUTPUT_DIR="${OUTPUT_DIR}/${RESEARCH_TAG}"
}
research_prepare_test() {
  # 新开关优先；旧开关兼容，同时指定且不同则拒绝。
  if [[ -n "${module1:-}" && -n "${dpyytj:-}" && "${module1}" != "${dpyytj}" ]]; then echo "[ERROR] module1 conflicts with dpyytj" >&2; exit 2; fi
  if [[ -n "${module2:-}" && -n "${dsccxf:-}" && "${module2}" != "${dsccxf}" ]]; then echo "[ERROR] module2 conflicts with dsccxf" >&2; exit 2; fi
  module1="${module1:-${dpyytj:-}}"
  module2="${module2:-${dsccxf:-}}"
  RESEARCH_NAMES=(module1 module2 dpyytj_stages dpyytj_gain dpyytj_window dpyytj_eps dsccxf_stages dsccxf_gain dsccxf_window dsccxf_eps)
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
