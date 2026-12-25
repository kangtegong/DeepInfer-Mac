#!/bin/bash
# 34.8K-token BF16 prompt through the server's worker with 2,048-token chunks, cache 3 GiB: is the lower prefill peak of the Q8 rows due to Q8 or to chunking?
OUT="$HOME/deepinfer-m1/results/rolling34"; SLAB="$HOME/models/qwen3-30b-a3b-slab"; REPO="$HOME/deepinfer-m1/DeepInfer-Mac"
mkdir -p "$OUT"; rm -f "$OUT/DONE"
cp "$HOME/m1-kit/entry_mac_sweep.py" "$HOME/m1-kit/entry_mac_context.py" "$REPO/experiments/"
cd "$REPO/experiments" || exit 1
unset DEEPINFER_KEEP_WARM
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap: $(sysctl -n vm.swapusage) | load: $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1)" >> "$OUT/run.log"; }
say "start commit=$(git rev-parse --short HEAD) diff=[$(git status --short deepinfer_mac scripts | tr '\n' ' ')]"
../.venv/bin/python entry_mac_context.py run "$SLAB" --rows 2560 --cache 3 --kv-bits 16 --rolling --chunk 2048 --task copy --query 0 --tokens 64 \
  --swap-limit-mb 1024 --out "$OUT/rolling34.jsonl" >> "$OUT/run.log" 2>> "$OUT/run.err"
say "done 16:3:2048"
say "end"; echo done > "$OUT/DONE"
