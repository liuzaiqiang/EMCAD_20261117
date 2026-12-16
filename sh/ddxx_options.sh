# Source after project path and output root have been resolved. Explicit CLI only.
# Training defaults off; testing omitted switches are restored from checkpoint config.
ddxx_options() {
  local phase="$1" key value
  DDXX_ARGS=()
  for key in use_module1 use_module2 module1_width module1_gain module1_window module1_eps module2_gain module2_window module2_eps module2_temperature; do
    value="${!key:-}"
    if [[ "$phase" == train && "$key" == use_module* ]]; then value="${value:-0}"; fi
    if [[ -n "$value" ]]; then
      if [[ "$key" == use_module* && ! "$value" =~ ^[01]$ ]]; then
        echo "[ERROR] $key must be 0 or 1" >&2; return 2
      fi
      DDXX_ARGS+=("--$key" "$value")
    fi
  done
  if [[ "$phase" == train ]]; then
    case "${use_module1:-0}${use_module2:-0}" in
      00) DDXX_MODE=baseline;;
      10) DDXX_MODE=module_a;;
      01) DDXX_MODE=module_b;;
      11) DDXX_MODE=module_ab;;
      *) return 2;;
    esac
    DDXX_OUTPUT_DIR="${OUTPUT_DIR}/${DDXX_MODE}"
  else
    DDXX_MODE=from_checkpoint
  fi
  printf -v DDXX_CONFIG '%q ' "${DDXX_ARGS[@]}"
  echo "[DDXX] mode=${DDXX_MODE} cli=${DDXX_CONFIG}"
}
