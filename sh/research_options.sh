#!/usr/bin/env bash
# Source from a launcher after setting PROJECT_DIR and PYTHON_BIN.
read_research_options() {
  local entry="$1"
  local config_file="${2:-}"
  local key value research_meta
  local -a config_args=()
  test -f "${PROJECT_DIR}/${entry}" || {
    echo "[ERROR] Missing entry: ${PROJECT_DIR}/${entry}" >&2
    return 2
  }

  RESEARCH_ARGS=()
  for key in use_module1 use_module2; do
    if [[ -v "${key}" ]]; then
      value="${!key}"
    elif [[ -n "${config_file}" ]]; then
      continue
    else
      value=0
    fi
    [[ "${value}" =~ ^[01]$ ]] || {
      echo "[ERROR] ${key} must be 0 or 1" >&2
      return 2
    }
    RESEARCH_ARGS+=("--${key}" "${value}")
  done
  for key in module1_width module1_gain module1_scale module2_width module2_gain module2_scale; do
    if [[ -v "${key}" ]]; then
      RESEARCH_ARGS+=("--${key}" "${!key}")
    fi
  done
  if [[ -n "${config_file}" ]]; then
    config_args=(--config "${config_file}")
  fi
  research_meta="$("${PYTHON_BIN}" -m lib.research_options "${config_args[@]}" "${RESEARCH_ARGS[@]}")" || return $?
  research_meta="${research_meta//$'\r'/}"
  RESEARCH_MODE="${research_meta%%$'\n'*}"
  RESEARCH_CONFIG="${research_meta#*$'\n'}"
}
