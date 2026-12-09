#!/usr/bin/env bash
# 统一开关 module1=dpyytj，module2=fxlkhf；模块含义：dpyytj=低频语义调节；fxlkhf=方向轮廓恢复。默认两者关闭。
research_prepare_train() {
  module1="${module1:-0}"
  module2="${module2:-0}"
  dpyytj_stages="${dpyytj_stages:-1,2,3}"
  dpyytj_gain="${dpyytj_gain:-0.1}"
  dpyytj_window="${dpyytj_window:-3}"
  dpyytj_eps="${dpyytj_eps:-1e-4}"
  fxlkhf_stages="${fxlkhf_stages:-1,2}"
  fxlkhf_gain="${fxlkhf_gain:-0.1}"
  fxlkhf_window="${fxlkhf_window:-3}"
  fxlkhf_eps="${fxlkhf_eps:-1e-4}"
  RESEARCH_NAMES=(module1 module2 dpyytj_stages dpyytj_gain dpyytj_window dpyytj_eps fxlkhf_stages fxlkhf_gain fxlkhf_window fxlkhf_eps)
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
    01) RESEARCH_TAG=module_b_fxlkhf ;;
    11) RESEARCH_TAG=module_ab_dpyytj_fxlkhf ;;
  esac
  RESEARCH_OUTPUT_DIR="${OUTPUT_DIR}/${RESEARCH_TAG}"
}
research_prepare_test() {
  module1="${module1:-}"
  module2="${module2:-}"
  RESEARCH_NAMES=(module1 module2 dpyytj_stages dpyytj_gain dpyytj_window dpyytj_eps fxlkhf_stages fxlkhf_gain fxlkhf_window fxlkhf_eps)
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
