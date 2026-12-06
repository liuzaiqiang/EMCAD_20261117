#!/usr/bin/env bash
# 仅用于 Synapse 独立测试；保留真实 Python PID 和退出码。
set -u
pidfile="$1"; exitfile="$2"; shift 2
"$@" &
pid=$!
printf '%s\n' "$pid" > "$pidfile"
printf '[INFO] TEST_PID=%s\n' "$pid"
trap 'kill -TERM "$pid" 2>/dev/null || true' TERM INT
while true; do
    wait "$pid"; rc=$?
    if kill -0 "$pid" 2>/dev/null; then continue; fi
    break
done
trap - TERM INT
printf '%s\n' "$rc" > "$exitfile.tmp"
mv -f "$exitfile.tmp" "$exitfile"
printf '[INFO] TASK_EXIT_CODE=%s\n' "$rc"
case "$rc" in
    137) echo '[ERROR] SIGKILL: inspect kernel OOM/cgroup logs and external termination.' ;;
    139) echo '[ERROR] SIGSEGV: inspect native library, CUDA and kernel diagnostics.' ;;
    143) echo '[ERROR] SIGTERM: process terminated.' ;;
esac
exit "$rc"
