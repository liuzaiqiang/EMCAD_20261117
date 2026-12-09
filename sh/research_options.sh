#!/usr/bin/env bash
# 本分支独立消融开关：jbtjjz=局部统计校准；fxlkhf=方向轮廓恢复。默认两者关闭。
research_prepare_train() {
  jbtjjz="${jbtjjz:-0}"
  jbtjjz_stages="${jbtjjz_stages:-1,2,3}"
  jbtjjz_gain="${jbtjjz_gain:-0.1}"
  jbtjjz_window="${jbtjjz_window:-3}"
  jbtjjz_eps="${jbtjjz_eps:-1e-4}"
  fxlkhf="${fxlkhf:-0}"
  fxlkhf_stages="${fxlkhf_stages:-1,2}"
  fxlkhf_gain="${fxlkhf_gain:-0.1}"
  fxlkhf_window="${fxlkhf_window:-3}"
  fxlkhf_eps="${fxlkhf_eps:-1e-4}"
  RESEARCH_NAMES=(jbtjjz fxlkhf jbtjjz_stages jbtjjz_gain jbtjjz_window jbtjjz_eps fxlkhf_stages fxlkhf_gain fxlkhf_window fxlkhf_eps)
  RESEARCH_ARGS=()
  local name
  for name in jbtjjz fxlkhf; do
    [[ "${!name}" =~ ^[01]$ ]] || { echo "[ERROR] $name must be 0 or 1" >&2; exit 2; }
  done
  for name in "${RESEARCH_NAMES[@]}"; do
    RESEARCH_ARGS+=("--$name" "${!name}")
  done
  case "${jbtjjz}${fxlkhf}" in
    00) RESEARCH_TAG=baseline ;;
    10) RESEARCH_TAG=module_a_jbtjjz ;;
    01) RESEARCH_TAG=module_b_fxlkhf ;;
    11) RESEARCH_TAG=module_ab_jbtjjz_fxlkhf ;;
  esac
  RESEARCH_OUTPUT_DIR="${OUTPUT_DIR}/${RESEARCH_TAG}"
}
research_prepare_test() {
  RESEARCH_NAMES=(jbtjjz fxlkhf jbtjjz_stages jbtjjz_gain jbtjjz_window jbtjjz_eps fxlkhf_stages fxlkhf_gain fxlkhf_window fxlkhf_eps)
  RESEARCH_ARGS=()
  RESEARCH_TAG=checkpoint_auto
  local name value
  for name in "${RESEARCH_NAMES[@]}"; do
    value="${!name-}"
    if [[ -n "$value" ]]; then
      if [[ "$name" == "jbtjjz" || "$name" == "fxlkhf" ]]; then
        [[ "$value" =~ ^[01]$ ]] || { echo "[ERROR] $name must be 0 or 1" >&2; exit 2; }
      fi
      RESEARCH_ARGS+=("--$name" "$value")
    else
      printf -v "$name" '%s' auto
    fi
  done
}
