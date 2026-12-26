#!/bin/bash
# On the base M1: layers 0-2 of DeepSeek-V4.1-Flash on the real weights, a long prefill (layer 2 is an index layer),
# engine files of PR #36 (8b429ad). m1ix.sh <tag> <tokens> <mode:option> ...  e.g. block:0 block:1 auto:0 auto:1
W=$HOME/deepinfer-m1/results/dsreal; OUT=$W/out; REPO=$HOME/deepinfer-m1/DeepInfer-Mac-idx36; PY=$HOME/deepinfer-m1/DeepInfer-Mac/.venv/bin/python
mkdir -p $OUT; TAG=$1; TOKENS=$2; shift 2
export PYTHONPATH="$REPO:$REPO/scripts"
$PY -I $W/soc_trace.py --interval 0.5 > $OUT/$TAG.soc.jsonl 2> $OUT/$TAG.soc.err & SOC=$!
trap 'kill $SOC 2>/dev/null' EXIT
sleep 3
for spec in "$@"; do
  mode=${spec%%:*}; opt=${spec#*:}
  if [ "$opt" = 1 ]; then export DEEPINFER_BLOCK_WIDE_REDUCE=1; else unset DEEPINFER_BLOCK_WIDE_REDUCE; fi
  DEEPINFER_DENSE_MODE=$mode caffeinate -is $PY $W/ds_index.py ${LAYERS:-3} --tokens $TOKENS --cache-gb ${CACHE:-4} --arm $mode-$opt --repo $REPO --engine-commit 8b429ad --no-reference >> $OUT/$TAG.jsonl 2>> $OUT/$TAG.err
  rc=$?
  batt=$(pmset -g batt | head -1 | sed -e 's/Now drawing from //' | tr -d "'")
  busy=$(ps -Ao pcpu,comm -r | sed -n '2,4p' | awk '{n=split($2,a,"/"); printf "%s:%s ", $1, a[n]}')
  echo "[$(date '+%H:%M:%S')] $spec exit $rc | $batt | load $(sysctl -n vm.loadavg) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | busiest: $busy" >> $OUT/$TAG.log
  sleep 3
done
echo done > $OUT/$TAG.DONE
