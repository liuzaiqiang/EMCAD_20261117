#!/usr/bin/env bash
# 本分支独立消融开关：syxgjz=双源相关校准；dsccxf=多尺度残差修复。默认两者关闭。
research_prepare_train() {
  syxgjz="${syxgjz:-0}"
  syxgjz_stages="${syxgjz_stages:-1,2,3}"
  syxgjz_gain="${syxgjz_gain:-0.1}"
  syxgjz_window="${syxgjz_window:-3}"
  syxgjz_eps="${syxgjz_eps:-1e-4}"
  dsccxf="${dsccxf:-0}"
  dsccxf_stages="${dsccxf_stages:-1,2}"
  dsccxf_gain="${dsccxf_gain:-0.1}"
  dsccxf_window="${dsccxf_window:-3}"
  dsccxf_eps="${dsccxf_eps:-1e-4}"
  RESEARCH_NAMES=(syxgjz dsccxf syxgjz_stages syxgjz_gain syxgjz_window syxgjz_eps dsccxf_stages dsccxf_gain dsccxf_window dsccxf_eps)
  RESEARCH_ARGS=()
  local name
  for name in syxgjz dsccxf; do
    [[ "${!name}" =~ ^[01]$ ]] || { echo "[ERROR] $name must be 0 or 1" >&2; exit 2; }
  done
  for name in "${RESEARCH_NAMES[@]}"; do
    RESEARCH_ARGS+=("--$name" "${!name}")
  done
  case "${syxgjz}${dsccxf}" in
    00) RESEARCH_TAG=baseline ;;
    10) RESEARCH_TAG=module_a_syxgjz ;;
    01) RESEARCH_TAG=module_b_dsccxf ;;
    11) RESEARCH_TAG=module_ab_syxgjz_dsccxf ;;
  esac
  RESEARCH_OUTPUT_DIR="${OUTPUT_DIR}/${RESEARCH_TAG}"
}
research_prepare_test() {
  RESEARCH_NAMES=(syxgjz dsccxf syxgjz_stages syxgjz_gain syxgjz_window syxgjz_eps dsccxf_stages dsccxf_gain dsccxf_window dsccxf_eps)
  RESEARCH_ARGS=()
  RESEARCH_TAG=checkpoint_auto
  local name value
  for name in "${RESEARCH_NAMES[@]}"; do
    value="${!name-}"
    if [[ -n "$value" ]]; then
      if [[ "$name" == "syxgjz" || "$name" == "dsccxf" ]]; then
        [[ "$value" =~ ^[01]$ ]] || { echo "[ERROR] $name must be 0 or 1" >&2; exit 2; }
      fi
      RESEARCH_ARGS+=("--$name" "$value")
    else
      printf -v "$name" '%s' auto
    fi
  done
}
