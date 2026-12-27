#!/bin/bash
# Base M1: DEEPINFER_SIMD_UNROLL and DEEPINFER_BLOCK_WIDE_REDUCE each alone and both, on the rebased head (an export of f99a0a4).
R=$HOME/deepinfer-m1/results/opt36; T=$HOME/deepinfer-m1/DeepInfer-Mac-idx36r; PY=$HOME/deepinfer-m1/DeepInfer-Mac/.venv/bin/python
rm -f $R/DONE $R/run*.jsonl $R/run.log $R/run.err
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | cut -d"'" -f2) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg)" >> $R/run.log; }
cd $T || exit 1
log "start f99a0a4 (export) | indexer $(shasum deepinfer_mac/model/flash_indexer_mlx.py | cut -c1-12) | $(sysctl -n machdep.cpu.brand_string) macOS $(sw_vers -productVersion)"
$PY $R/option_matrix.py $T --commit f99a0a4 --reps 6 > $R/run1.jsonl 2>> $R/run.err; log "run1 exit $?"
$PY $R/option_matrix.py $T --commit f99a0a4 --reps 6 --mirror > $R/run2.jsonl 2>> $R/run.err; log "run2 exit $?"
touch $R/DONE
