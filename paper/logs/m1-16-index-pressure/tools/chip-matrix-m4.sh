#!/bin/bash
# Base M4: the two kernels with DEEPINFER_SIMD_UNROLL=1 beside the unmodified paths (patched indexer of this change), then the probe on cfabcb3.
R="$1"; PATCHED="$2"; PLAIN="$3"; PY="$4"; K="$(cd "$(dirname "$0")" && pwd)"
rm -f "$R"/fix*.jsonl "$R"/probe-*.jsonl "$R"/fix.log "$R"/fix.err
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> "$R/fix.log"; }
cd "$PATCHED"
log "start $(git rev-parse --short HEAD) | indexer $(shasum deepinfer_mac/model/flash_indexer_mlx.py | cut -c1-12) | $(sysctl -n machdep.cpu.brand_string) $(sysctl -n hw.model) macOS $(sw_vers -productVersion)"
"$PY" "$K/chip_matrix.py" . --suite l20 --suite gather3 --reps 6 > "$R/fix1.jsonl" 2>> "$R/fix.err"; log "fix1 exit $?"
"$PY" "$K/chip_matrix.py" . --suite l20 --suite gather3 --reps 6 --mirror > "$R/fix2.jsonl" 2>> "$R/fix.err"; log "fix2 exit $?"
cd "$PLAIN"
log "probe on $(git rev-parse --short HEAD) | indexer $(shasum deepinfer_mac/model/flash_indexer_mlx.py | cut -c1-12)"
"$PY" "$K/unroll_probe.py" . --capture m4-layer2-262144.npz --reps 6 > "$R/probe-262k.jsonl" 2>> "$R/fix.err"; log "probe 262k exit $?"
"$PY" "$K/unroll_probe.py" . --capture m4-layer2-524288.npz --reps 6 > "$R/probe-524k.jsonl" 2>> "$R/fix.err"; log "probe 524k exit $?"
log "end"
