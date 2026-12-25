#!/bin/bash
# Wired-limit A/B on the M1. A: 8.3K-token prefill, baseline engine. B: short-prompt decode at cache 9, keep-warm tree.
# "on" = mx.set_wired_limit(device max_recommended_working_set_size) before loading; "off" = MLX default.
OUT="$HOME/deepinfer-m1/results/wired"; SLAB="$HOME/models/qwen3-30b-a3b-slab"
BASE="$HOME/deepinfer-m1/DeepInfer-Mac"; KW="$HOME/deepinfer-m1/DeepInfer-Mac-keepwarm"; PY="$BASE/.venv/bin/python"
mkdir -p "$OUT"; rm -f "$OUT/A.DONE" "$OUT/B.DONE"
cp "$HOME/m1-kit/entry_mac_sweep.py" "$HOME/m1-kit/entry_mac_context.py" "$BASE/experiments/"
cp "$HOME/m1-kit/entry_mac_sweep.py" "$KW/experiments/entry_mac_sweep.py"
unset DEEPINFER_KEEP_WARM
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap: $(sysctl -n vm.swapusage) | load: $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1)" >> "$OUT/run.log"; }
say "start A commit=$(git -C "$BASE" rev-parse --short HEAD)"
cd "$BASE/experiments" || exit 1
for arm in 7.5:off 7.5:on 7.5:on 7.5:off 4:on; do
  cache="${arm%%:*}"; w="${arm##*:}"; extra=""; [ "$w" = on ] && extra="--wired-limit-gib 0"
  "$PY" entry_mac_context.py run "$SLAB" --rows 640 --cache "$cache" --kv-bits 16 $extra --task copy --query 0 --tokens 64 \
    --swap-limit-mb 1024 --out "$OUT/A-$w.jsonl" >> "$OUT/run.log" 2>> "$OUT/run.err"
  say "A done $arm"; sleep 20
done
echo done > "$OUT/A.DONE"
export PYTHONPATH="$KW:$KW/scripts"; cd "$KW" || exit 1
CASES="--case explain --case story --case code --case zh --case science --case history"
say "start B"
for arm in 0:off 0:on 1:off 1:on 1:on 1:off 0:on 0:off; do
  kw="${arm%%:*}"; w="${arm##*:}"; extra=""; [ "$w" = on ] && extra="--wired-limit-gib 0"
  "$PY" experiments/entry_mac_sweep.py sweep "$SLAB" $CASES --tokens 64 --repeat 1 --cache 9 --keep-warm "$kw" $extra \
    --out "$OUT/B-kw$kw-$w.jsonl" >> "$OUT/run.log" 2>> "$OUT/run.err"
  say "B done $arm"; sleep 15
done
say "end"; echo done > "$OUT/B.DONE"
