#!/bin/bash
# D3: what about a helper process changes the M4's GPU clock? Model-free pacing probe (one fp16 matmul per unit, an
# 8 ms sleep after each, 40 s after 15 s idle) and the DeepSeek decode of d1.sh, each beside one helper:
#   none | sleep (20 us sleeps, default QoS) | spin (never sleeps, default QoS) | sleep-bg, spin-bg (same, taskpolicy -b)
W=$WORK; OUT=$W/out; REPO=$REPO
PY=python; DL=83050; G=$PR39
TAG=${1:-d3}; shift
kill -STOP $DL 2>/dev/null && echo "[$(date '+%H:%M:%S')] download stopped" >> $OUT/$TAG.log
trap 'kill -CONT $DL 2>/dev/null; kill $SOC $H 2>/dev/null; echo "[$(date "+%H:%M:%S")] download continued" >> $OUT/$TAG.log' EXIT
$PY -I $G/scripts/soc_trace.py --interval 0.25 > $OUT/$TAG.soc.jsonl 2> $OUT/$TAG.soc.err & SOC=$!
sleep 2
helper() {  # helper <kind> ; sets H
  H=
  case "$1" in
    sleep) $PY -I $W/ext_helper.py sleep $OUT/$TAG.helpers.jsonl & H=$!;;
    spin) $PY -I $W/ext_helper.py spin $OUT/$TAG.helpers.jsonl & H=$!;;
    sleep-bg) taskpolicy -b $PY -I $W/ext_helper.py sleep $OUT/$TAG.helpers.jsonl & H=$!;;
    spin-bg) taskpolicy -b $PY -I $W/ext_helper.py spin $OUT/$TAG.helpers.jsonl & H=$!;;
  esac
  [ -n "$H" ] && sleep 1
}
for spec in "$@"; do
  what=${spec%%:*}; kind=${spec#*:}
  helper $kind
  if [ "$what" = probe ]; then
    (cd $G && caffeinate -is $PY -I scripts/bench_gpu_idle_gap.py --patterns ${PATTERN:-io8} --seconds 40 --cool-s 15 --out $OUT/$TAG.probe-$kind.json) >> $OUT/$TAG.probe.txt 2>> $OUT/$TAG.err
    rc=$?
  else
    PYTHONPATH="$REPO:$REPO/scripts:$HOME/pil" caffeinate -is $PY $W/ds_layers.py 10 --tokens 64 --passes 3 --cache-gb 8 --arm $kind --repo $REPO --engram-cache $OUT/engram-decode.npz --engram-missing error >> $OUT/$TAG.jsonl 2>> $OUT/$TAG.err
    rc=$?
  fi
  [ -n "$H" ] && { kill $H 2>/dev/null; wait $H 2>/dev/null; }
  echo "[$(date '+%H:%M:%S')] $what $kind exit $rc | load $(sysctl -n vm.loadavg)" >> $OUT/$TAG.log
  sleep 2
done
echo done > $OUT/$TAG.DONE
