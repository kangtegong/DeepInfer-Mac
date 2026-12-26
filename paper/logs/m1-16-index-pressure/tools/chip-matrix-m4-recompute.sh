#!/bin/bash
# Base M4: PR #20's recompute and `block` without and with DEEPINFER_BLOCK_WIDE_REDUCE=1 (the indexer of this change), then the steps of recompute.
R="$1"; PATCHED="$2"; PY="$3"; K="$(cd "$(dirname "$0")" && pwd)"
rm -f "$R"/recompute*.jsonl "$R"/stages-*.jsonl "$R"/recompute.log "$R"/recompute.err
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> "$R/recompute.log"; }
cd "$PATCHED"
log "start $(git rev-parse --short HEAD) | indexer $(shasum deepinfer_mac/model/flash_indexer_mlx.py | cut -c1-12) | $(sysctl -n machdep.cpu.brand_string) $(sysctl -n hw.model) macOS $(sw_vers -productVersion)"
"$PY" "$K/chip_matrix.py" . --suite dense --group recompute --reps 6 > "$R/recompute1.jsonl" 2>> "$R/recompute.err"; log "recompute1 exit $?"
"$PY" "$K/chip_matrix.py" . --suite dense --group recompute --reps 6 --mirror > "$R/recompute2.jsonl" 2>> "$R/recompute.err"; log "recompute2 exit $?"
"$PY" "$K/recompute_stages.py" . --capture m4-layer2-262144.npz --reps 12 > "$R/stages-262144.jsonl" 2>> "$R/recompute.err"; log "stages 262144 exit $?"
log "end"
