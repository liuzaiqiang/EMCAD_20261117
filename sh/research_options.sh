#!/usr/bin/env bash
# 本分支独立消融开关：syxgjz=双源相关校准；fxlkhf=方向轮廓恢复。默认两者关闭。
research_prepare_train() {
  syxgjz="${syxgjz:-0}"
  syxgjz_stages="${syxgjz_stages:-1,2,3}"
  syxgjz_gain="${syxgjz_gain:-0.1}"
  syxgjz_window="${syxgjz_window:-3}"
  syxgjz_eps="${syxgjz_eps:-1e-4}"
  fxlkhf="${fxlkhf:-0}"
  fxlkhf_stages="${fxlkhf_stages:-1,2}"
  fxlkhf_gain="${fxlkhf_gain:-0.1}"
  fxlkhf_window="${fxlkhf_window:-3}"
  fxlkhf_eps="${fxlkhf_eps:-1e-4}"
  RESEARCH_NAMES=(syxgjz fxlkhf syxgjz_stages syxgjz_gain syxgjz_window syxgjz_eps fxlkhf_stages fxlkhf_gain fxlkhf_window fxlkhf_eps)
  RESEARCH_ARGS=()
  local name
  for name in syxgjz fxlkhf; do
    [[ "${!name}" =~ ^[01]$ ]] || { echo "[ERROR] $name must be 0 or 1" >&2; exit 2; }
  done
  for name in "${RESEARCH_NAMES[@]}"; do
    RESEARCH_ARGS+=("--$name" "${!name}")
  done
  case "${syxgjz}${fxlkhf}" in
    00) RESEARCH_TAG=baseline ;;
    10) RESEARCH_TAG=module_a_syxgjz ;;
    01) RESEARCH_TAG=module_b_fxlkhf ;;
    11) RESEARCH_TAG=module_ab_syxgjz_fxlkhf ;;
  esac
  RESEARCH_OUTPUT_DIR="${OUTPUT_DIR}/${RESEARCH_TAG}"
}
research_prepare_test() {
  RESEARCH_NAMES=(syxgjz fxlkhf syxgjz_stages syxgjz_gain syxgjz_window syxgjz_eps fxlkhf_stages fxlkhf_gain fxlkhf_window fxlkhf_eps)
  RESEARCH_ARGS=()
  RESEARCH_TAG=checkpoint_auto
  local name value
  for name in "${RESEARCH_NAMES[@]}"; do
    value="${!name-}"
    if [[ -n "$value" ]]; then
      if [[ "$name" == "syxgjz" || "$name" == "fxlkhf" ]]; then
        [[ "$value" =~ ^[01]$ ]] || { echo "[ERROR] $name must be 0 or 1" >&2; exit 2; }
      fi
      RESEARCH_ARGS+=("--$name" "$value")
    else
      printf -v "$name" '%s' auto
    fi
  done
}
