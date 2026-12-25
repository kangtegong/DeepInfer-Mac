#!/bin/bash
# scripts/bench_keepwarm_vs_slack.py, unchanged, with the repo's 5-second telemetry logger beside it.
R=~/deepinfer-m1/results/kwbench; mkdir -p $R; cd ~/deepinfer-m1/DeepInfer-Mac
tag=$1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1 | cut -d"'" -f2) | lid closed $(ioreg -r -k AppleClamshellState -d 4 | grep -m1 AppleClamshellState | awk '{print $NF}') | mediaanalysisd cpu% $(ps -o pcpu= -p "$(pgrep -x mediaanalysisd | head -1)" 2>/dev/null)" >> $R/run.log; }
.venv/bin/python scripts/sys_telemetry.py $R/telemetry-$tag.jsonl 5 & TEL=$!
log "start $tag $(git rev-parse --short HEAD)"
.venv/bin/python scripts/bench_keepwarm_vs_slack.py $R/kw-$tag.json > $R/kw-$tag.log 2>> $R/run.err
log "done $tag exit $?"
kill $TEL
