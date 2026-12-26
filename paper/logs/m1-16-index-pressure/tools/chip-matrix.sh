#!/bin/bash
# Every opt-in of the index path on the base M1, unmodified engine at cfabcb3: two runs, the second with the arms mirrored.
R=~/runs/chip-matrix; mkdir -p $R; rm -f $R/run*.jsonl $R/victim.jsonl $R/chip.log $R/chip.err $R/chip.DONE
cd ~/deepinfer-m1/DeepInfer-Mac
PY=.venv/bin/python; T=~/m1-kit/chip_matrix.py
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> $R/chip.log; }
log "start $(git rev-parse --short HEAD) | indexer $(shasum deepinfer_mac/model/flash_indexer_mlx.py | cut -c1-12) | ops $(shasum deepinfer_mac/model/ops.py | cut -c1-12)"
$PY $T . --reps 6 > $R/run1.jsonl 2>> $R/chip.err; log "run1 exit $?"
$PY $T . --reps 6 --mirror > $R/run2.jsonl 2>> $R/chip.err; log "run2 exit $?"
$PY experiments/qwen_victim_sort_replay.py --slots 202 1618 3236 > $R/victim.jsonl 2>> $R/chip.err; log "victim exit $?"
log "end"; touch $R/chip.DONE
