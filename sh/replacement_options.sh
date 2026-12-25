# 通用预检：在创建实验目录和启动后台进程之前解析结构参数。
# 测试时未显式设置的参数由 checkpoint 对应的 config.json 恢复。
prepare_replacement() {
  local phase="$1" entry="$2" config="${3:-}"
  local name
  local -a config_args=()
  [[ -f "${entry}" ]] || { echo "[ERROR] Missing entry: ${entry}" >&2; return 2; }
  command -v "${PYTHON_BIN}" >/dev/null || { echo "[ERROR] Missing Python: ${PYTHON_BIN}" >&2; return 2; }
  WAIT_FOR_RESULT="${WAIT_FOR_RESULT:-1}"
  case "${WAIT_FOR_RESULT}" in 0|1) ;; *) echo "[ERROR] WAIT_FOR_RESULT must be 0 or 1" >&2; return 2 ;; esac
  REPLACEMENT_ARGS=()
  if [[ "${phase}" == train ]]; then
    REPLACEMENT_ARGS+=(--use_module1 "${use_module1-0}" --use_module2 "${use_module2-0}")
  else
    config_args+=(--checkpoint-config "${config}")
    for name in use_module1 use_module2; do
      if [[ -v "${name}" ]]; then REPLACEMENT_ARGS+=("--${name}" "${!name}"); fi
    done
  fi
  for name in module1_strength module1_scale_floor module2_temperature module2_window module2_epsilon; do
    if [[ -v "${name}" ]]; then REPLACEMENT_ARGS+=("--${name}" "${!name}"); fi
  done
  ABLATION_MODE="$("${PYTHON_BIN}" -m lib.replacement_options "${config_args[@]}" "${REPLACEMENT_ARGS[@]}")"
}

wait_for_research_run() {
  # 队列 source 启动器后自行 wait，保留其错误传播和信号处理方式。
  if [[ "${WAIT_FOR_RESULT}" == 1 && "$2" == "$0" && "${0##*/}" != run_seed_queue.sh ]]; then
    wait "$1"
  fi
}
