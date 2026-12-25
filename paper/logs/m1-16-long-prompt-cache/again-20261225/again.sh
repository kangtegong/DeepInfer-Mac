#!/bin/bash
# Is the slower first token at a larger expert cache a one-time cost? Same 8.3K-token BF16 request twice in one process.
OUT="$HOME/deepinfer-m1/results/again"; SLAB="$HOME/models/qwen3-30b-a3b-slab"; REPO="$HOME/deepinfer-m1/DeepInfer-Mac"
mkdir -p "$OUT"; rm -f "$OUT/DONE"
cp "$HOME/m1-kit/entry_mac_sweep.py" "$HOME/m1-kit/entry_mac_context.py" "$REPO/experiments/"
cd "$REPO/experiments" || exit 1
unset DEEPINFER_KEEP_WARM
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap: $(sysctl -n vm.swapusage) | load: $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1)" >> "$OUT/run.log"; }
say "start commit=$(git rev-parse --short HEAD)"
for cache in 7.5 4; do
  ../.venv/bin/python entry_mac_context.py run "$SLAB" --rows 640 --cache "$cache" --kv-bits 16 --again 2 --task copy --query 0 --tokens 64 \
    --swap-limit-mb 1024 --out "$OUT/again.jsonl" >> "$OUT/run.log" 2>> "$OUT/run.err"
  say "done $cache"; sleep 20
done
say "end"; echo done > "$OUT/DONE"
