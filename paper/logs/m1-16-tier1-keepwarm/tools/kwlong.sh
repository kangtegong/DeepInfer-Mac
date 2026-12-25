#!/bin/bash
# Regime 2 of the keep-warm bench with 200 cycles per arm (about 11 minutes each), telemetry logger beside it.
R=~/deepinfer-m1/results/kwlong; mkdir -p $R; cd ~/deepinfer-m1/DeepInfer-Mac
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1 | cut -d"'" -f2) | lid closed $(ioreg -r -k AppleClamshellState -d 4 | grep -m1 AppleClamshellState | awk '{print $NF}') | mediaanalysisd cpu% $(ps -o pcpu= -p "$(pgrep -x mediaanalysisd | head -1)" 2>/dev/null)" >> $R/run.log; }
.venv/bin/python scripts/sys_telemetry.py $R/telemetry.jsonl 5 & TEL=$!
log "start $(git rev-parse --short HEAD)"
.venv/bin/python ~/m1-kit/kw_long.py "$PWD" $R/kw-long.json 200 > $R/kw-long.log 2>> $R/run.err
log "done exit $?"
kill $TEL
touch $R/DONE
