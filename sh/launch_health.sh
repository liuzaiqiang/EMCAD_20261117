#!/usr/bin/env bash
# PID is the waitable supervisor; PID_FILE contains the actual Python PID.
emcad_confirm_launch() {
  local supervisor="$1" attempt rc actual
  printf '%s\n' "$supervisor" > "${RUN_DIR}/supervisor.pid"
  for ((attempt=0; attempt<100; attempt++)); do
    [[ -s "${PID_FILE}" || -s "${EXIT_CODE_FILE}" ]] && break
    kill -0 "$supervisor" 2>/dev/null || break
    sleep 0.05
  done
  if [[ ! -s "${PID_FILE}" ]]; then
    printf '[ERROR] Supervisor did not publish Python PID; inspect %s\n' "$LOG_FILE" | tee -a "$LOG_FILE" >&2
    return 1
  fi
  actual="$(cat "$PID_FILE")"
  sleep 0.2
  if [[ -s "$EXIT_CODE_FILE" ]]; then
    rc="$(cat "$EXIT_CODE_FILE")"
    printf '[INFO] Task already exited: code=%s\n' "$rc" | tee -a "$LOG_FILE"
    return "$rc"
  fi
  if ! kill -0 "$supervisor" 2>/dev/null || ! kill -0 "$actual" 2>/dev/null; then
    # Give supervisor time to publish an exit status when child exits immediately.
    for ((attempt=0; attempt<20; attempt++)); do
      [[ -s "$EXIT_CODE_FILE" ]] && break
      sleep 0.05
    done
    if [[ -s "$EXIT_CODE_FILE" ]]; then
      rc="$(cat "$EXIT_CODE_FILE")"
      printf '[INFO] Task exited during startup: code=%s\n' "$rc" | tee -a "$LOG_FILE"
      return "$rc"
    fi
    printf '[ERROR] Task disappeared before exit status; inspect %s\n' "$LOG_FILE" | tee -a "$LOG_FILE" >&2
    return 1
  fi
  printf '[INFO] PID=%s\n[INFO] SUPERVISOR_PID=%s\n[INFO] PID_FILE=%s\n[INFO] EXIT_CODE_FILE=%s\n' \
    "$actual" "$supervisor" "$PID_FILE" "$EXIT_CODE_FILE" | tee -a "$LOG_FILE"
}
