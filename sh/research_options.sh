#!/usr/bin/env bash
# 本分支独立消融开关：fxyzjz=方向一致校准；dsccxf=多尺度残差修复。默认两者关闭。
research_prepare_train() {
  fxyzjz="${fxyzjz:-0}"
  fxyzjz_stages="${fxyzjz_stages:-1,2,3}"
  fxyzjz_gain="${fxyzjz_gain:-0.1}"
  fxyzjz_window="${fxyzjz_window:-3}"
  fxyzjz_eps="${fxyzjz_eps:-1e-4}"
  dsccxf="${dsccxf:-0}"
  dsccxf_stages="${dsccxf_stages:-1,2}"
  dsccxf_gain="${dsccxf_gain:-0.1}"
  dsccxf_window="${dsccxf_window:-3}"
  dsccxf_eps="${dsccxf_eps:-1e-4}"
  RESEARCH_NAMES=(fxyzjz dsccxf fxyzjz_stages fxyzjz_gain fxyzjz_window fxyzjz_eps dsccxf_stages dsccxf_gain dsccxf_window dsccxf_eps)
  RESEARCH_ARGS=()
  local name
  for name in fxyzjz dsccxf; do
    [[ "${!name}" =~ ^[01]$ ]] || { echo "[ERROR] $name must be 0 or 1" >&2; exit 2; }
  done
  for name in "${RESEARCH_NAMES[@]}"; do
    RESEARCH_ARGS+=("--$name" "${!name}")
  done
  case "${fxyzjz}${dsccxf}" in
    00) RESEARCH_TAG=baseline ;;
    10) RESEARCH_TAG=module_a_fxyzjz ;;
    01) RESEARCH_TAG=module_b_dsccxf ;;
    11) RESEARCH_TAG=module_ab_fxyzjz_dsccxf ;;
  esac
  RESEARCH_OUTPUT_DIR="${OUTPUT_DIR}/${RESEARCH_TAG}"
}
research_prepare_test() {
  RESEARCH_NAMES=(fxyzjz dsccxf fxyzjz_stages fxyzjz_gain fxyzjz_window fxyzjz_eps dsccxf_stages dsccxf_gain dsccxf_window dsccxf_eps)
  RESEARCH_ARGS=()
  RESEARCH_TAG=checkpoint_auto
  local name value
  for name in "${RESEARCH_NAMES[@]}"; do
    value="${!name-}"
    if [[ -n "$value" ]]; then
      if [[ "$name" == "fxyzjz" || "$name" == "dsccxf" ]]; then
        [[ "$value" =~ ^[01]$ ]] || { echo "[ERROR] $name must be 0 or 1" >&2; exit 2; }
      fi
      RESEARCH_ARGS+=("--$name" "$value")
    else
      printf -v "$name" '%s' auto
    fi
  done
}
