#!/bin/bash
# PR #20's recompute on the base M1: its stages, and DEEPINFER_BLOCK_WIDE_REDUCE=1 in its two kernels (patched indexer in an overlay).
R=~/runs/chip-matrix; rm -f $R/recompute*.jsonl $R/stages-*.jsonl $R/chip3.log $R/chip3.err $R/chip3.DONE
cd ~/deepinfer-m1/DeepInfer-Mac
PY=.venv/bin/python; O=~/deepinfer-m1/overlay-recompute
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> $R/chip3.log; }
log "start $(git rev-parse --short HEAD) | overlay indexer $(shasum $O/deepinfer_mac/model/flash_indexer_mlx.py | cut -c1-12)"
for c in 262144 393216 524288; do
  $PY ~/m1-kit/recompute_stages.py . --overlay $O --capture m4-layer2-$c.npz --reps 12 > $R/stages-$c.jsonl 2>> $R/chip3.err; log "stages $c exit $?"
done
$PY ~/m1-kit/chip_matrix.py . --overlay $O --suite dense --group recompute --reps 6 > $R/recompute1.jsonl 2>> $R/chip3.err; log "recompute1 exit $?"
$PY ~/m1-kit/chip_matrix.py . --overlay $O --suite dense --group recompute --reps 6 --mirror > $R/recompute2.jsonl 2>> $R/chip3.err; log "recompute2 exit $?"
log "end"; touch $R/chip3.DONE
