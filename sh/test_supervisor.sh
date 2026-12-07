#!/usr/bin/env bash
# Shared train/test supervisor: real Python PID, exact exit status, signal forwarding.
set -u
pidfile="$1"; exitfile="$2"; shift 2
pid=""
forward_term() { [[ -z "$pid" ]] || kill -TERM "$pid" 2>/dev/null || true; }
trap forward_term TERM INT
printf '[INFO] TASK_START time=%s supervisor_pid=%s\n' "$(date -Is)" "$$"
printf '[INFO] COMMAND='; printf '%q ' "$@"; printf '\n'
"$@" </dev/null &
pid=$!
printf '%s\n' "$pid" > "$pidfile.tmp" && mv -f "$pidfile.tmp" "$pidfile" || {
  kill -TERM "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  exit 1
}
printf '[INFO] TASK_PID=%s\n' "$pid"
while true; do
  wait "$pid"; rc=$?
  if kill -0 "$pid" 2>/dev/null; then continue; fi
  break
done
trap - TERM INT
printf '%s\n' "$rc" > "$exitfile.tmp" && mv -f "$exitfile.tmp" "$exitfile"
printf '[INFO] TASK_EXIT_CODE=%s time=%s\n' "$rc" "$(date -Is)"
case "$rc" in
  134) echo '[ERROR] SIGABRT: inspect native runtime diagnostics.' ;;
  137) echo '[ERROR] SIGKILL: inspect kernel OOM/cgroup logs and external termination.' ;;
  139) echo '[ERROR] SIGSEGV: inspect native library, CUDA and kernel diagnostics.' ;;
  143) echo '[ERROR] SIGTERM: process terminated.' ;;
esac
exit "$rc"
