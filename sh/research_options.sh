# Sourced by existing launchers, including each seed in run_seed_queue.sh.
module1="${module1-0}"
module2="${module2-0}"
MODULE1_WIDTH="${MODULE1_WIDTH-4}"
MODULE1_GAIN="${MODULE1_GAIN-0.1}"
MODULE2_WINDOW="${MODULE2_WINDOW-3}"
MODULE2_GAIN="${MODULE2_GAIN-0.1}"
[[ "$module1" =~ ^[01]$ && "$module2" =~ ^[01]$ ]] || { echo "[ERROR] module1/module2 must be 0 or 1" >&2; return 2; }
RESEARCH_ARGS=(--module1 "$module1" --module2 "$module2"
  --module1_width "$MODULE1_WIDTH" --module1_gain "$MODULE1_GAIN"
  --module2_window "$MODULE2_WINDOW" --module2_gain "$MODULE2_GAIN")
MODULE_TAG="$("$PYTHON_BIN" -m lib.research_options "${RESEARCH_ARGS[@]}")" || return 2
