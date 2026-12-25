#!/bin/bash
# Tier 1 of issue #2, unchanged command, at the checked-out commit.
R=~/deepinfer-m1/results/tier1b; mkdir -p $R; cd ~/deepinfer-m1/DeepInfer-Mac
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1 | cut -d"'" -f2) | mediaanalysisd cpu% $(ps -o pcpu= -p "$(pgrep -x mediaanalysisd | head -1)" 2>/dev/null)" >> $R/run.log; }
log "start $(git rev-parse --short HEAD)"
.venv/bin/python experiments/dosa_captured_ab.py > $R/tier1.jsonl 2> $R/run.err
log "done exit $?"
touch $R/DONE
