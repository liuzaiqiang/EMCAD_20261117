#!/usr/bin/env bash
# 统一开关 module1=yycyjz，module2=bjyzhf；模块含义：yycyjz=语义差异校正；bjyzhf=边界一致恢复。默认两者关闭。
research_prepare_train() {
  module1="${module1:-0}"
  module2="${module2:-0}"
  yycyjz_stages="${yycyjz_stages:-1,2,3}"
  yycyjz_gain="${yycyjz_gain:-0.1}"
  yycyjz_window="${yycyjz_window:-3}"
  yycyjz_eps="${yycyjz_eps:-1e-4}"
  bjyzhf_stages="${bjyzhf_stages:-1,2}"
  bjyzhf_gain="${bjyzhf_gain:-0.1}"
  bjyzhf_window="${bjyzhf_window:-3}"
  bjyzhf_eps="${bjyzhf_eps:-1e-4}"
  RESEARCH_NAMES=(module1 module2 yycyjz_stages yycyjz_gain yycyjz_window yycyjz_eps bjyzhf_stages bjyzhf_gain bjyzhf_window bjyzhf_eps)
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
    10) RESEARCH_TAG=module_a_yycyjz ;;
    01) RESEARCH_TAG=module_b_bjyzhf ;;
    11) RESEARCH_TAG=module_ab_yycyjz_bjyzhf ;;
  esac
  RESEARCH_OUTPUT_DIR="${OUTPUT_DIR}/${RESEARCH_TAG}"
}
research_prepare_test() {
  module1="${module1:-}"
  module2="${module2:-}"
  RESEARCH_NAMES=(module1 module2 yycyjz_stages yycyjz_gain yycyjz_window yycyjz_eps bjyzhf_stages bjyzhf_gain bjyzhf_window bjyzhf_eps)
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
