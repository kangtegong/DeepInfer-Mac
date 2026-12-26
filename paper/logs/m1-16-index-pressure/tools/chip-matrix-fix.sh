#!/bin/bash
# The two kernels with DEEPINFER_SIMD_UNROLL=1 (patched indexer in an overlay), beside the unmodified paths; then the probe.
R=~/runs/chip-matrix; rm -f $R/fix*.jsonl $R/probe-*.jsonl $R/chip2.log $R/chip2.err $R/chip2.DONE
cd ~/deepinfer-m1/DeepInfer-Mac
PY=.venv/bin/python; T=~/m1-kit/chip_matrix.py; O=~/deepinfer-m1/overlay-unroll
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> $R/chip2.log; }
log "start $(git rev-parse --short HEAD) | overlay indexer $(shasum $O/deepinfer_mac/model/flash_indexer_mlx.py | cut -c1-12)"
$PY $T . --overlay $O --suite l20 --suite gather3 --reps 6 > $R/fix1.jsonl 2>> $R/chip2.err; log "fix1 exit $?"
$PY $T . --overlay $O --suite l20 --suite gather3 --reps 6 --mirror > $R/fix2.jsonl 2>> $R/chip2.err; log "fix2 exit $?"
$PY ~/m1-kit/unroll_probe.py . --capture m4-layer2-262144.npz --reps 6 > $R/probe-262k.jsonl 2>> $R/chip2.err; log "probe 262k exit $?"
$PY ~/m1-kit/unroll_probe.py . --capture m4-layer2-524288.npz --reps 6 > $R/probe-524k.jsonl 2>> $R/chip2.err; log "probe 524k exit $?"
log "end"; touch $R/chip2.DONE
