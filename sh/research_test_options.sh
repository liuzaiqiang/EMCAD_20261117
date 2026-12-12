# Test defaults are restored from checkpoint config, never from training defaults.
for research_key in module1 module2 MODULE1_WIDTH MODULE1_GAIN MODULE2_WINDOW MODULE2_GAIN; do
  if [[ -v "$research_key" ]]; then
    EXTRA_ARGS+=("--${research_key,,}" "${!research_key}")
  fi
done
