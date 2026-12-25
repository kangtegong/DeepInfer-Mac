#!/bin/bash
# Swap floor by prompt length: ctxcache2.sh <name> "<rows:kvbits:cacheGiB[:prefill-chunk]> ..."
# One fresh driver invocation per arm, baseline engine (cfabcb3), same request as the earlier rows.
NAME="$1"; ARMS="$2"
REPO="$HOME/deepinfer-m1/DeepInfer-Mac"; SLAB="$HOME/models/qwen3-30b-a3b-slab"; OUT="$HOME/deepinfer-m1/results/ctx32"
mkdir -p "$OUT"; rm -f "$OUT/$NAME.DONE"
cp "$HOME/m1-kit/entry_mac_sweep.py" "$HOME/m1-kit/entry_mac_context.py" "$REPO/experiments/"
cd "$REPO/experiments" || exit 1
unset DEEPINFER_KEEP_WARM
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap: $(sysctl -n vm.swapusage) | load: $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1)" >> "$OUT/$NAME.log"; }
{ echo "== RSS top =="; ps -Ao rss,comm -m | head -12; echo "== CPU top =="; top -l 2 -n 8 -o cpu -stats pid,command,cpu,mem 2>/dev/null | awk '/^PID/{c++} c==2'; memory_pressure -Q | tail -1; } > "$OUT/$NAME.state.txt" 2>&1
say "start arms=[$ARMS] commit=$(git rev-parse --short HEAD)"
for arm in $ARMS; do
  IFS=: read -r rows bits cache chunk <<< "$arm"
  extra=""; [ -n "$chunk" ] && extra="--chunk $chunk"
  ../.venv/bin/python entry_mac_context.py run "$SLAB" --rows "$rows" --cache "$cache" --kv-bits "$bits" $extra \
    --task copy --query 0 --tokens 64 --swap-limit-mb 1024 --out "$OUT/$NAME.jsonl" >> "$OUT/$NAME.log" 2>> "$OUT/$NAME.err"
  say "done $arm"
  sleep 30
done
say "end"; echo done > "$OUT/$NAME.DONE"
