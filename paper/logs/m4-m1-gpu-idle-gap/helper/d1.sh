#!/bin/bash
# D1: layers 0-9 of DeepSeek-V4.1-Flash on the real weights, batch-1 decode of a fixed 64-token text, three passes per
# arm (the first fills the expert cache). Arms: nothing beside it; a separate process that only sleeps 20 us at a time;
# speculative reads off (SPEC_K=0); one 200 ms sleep per 3 s between tokens. Mirrored order. Download stopped meanwhile.
W=$WORK; OUT=$W/out; REPO=$REPO
PY=python; DL=83050; G=$PR39
S=$WORK/slow-reads-tools
export PYTHONPATH="$REPO:$REPO/scripts:$HOME/pil"
TAG=${1:-d1}
kill -STOP $DL 2>/dev/null && echo "[$(date '+%H:%M:%S')] download stopped" >> $OUT/$TAG.log
trap 'kill -CONT $DL 2>/dev/null; kill $SOC $DSK 2>/dev/null; echo "[$(date "+%H:%M:%S")] download continued" >> $OUT/$TAG.log' EXIT
$PY -I $G/scripts/soc_trace.py --interval 0.25 > $OUT/$TAG.soc.jsonl 2> $OUT/$TAG.soc.err & SOC=$!
$PY -I $S/disk_sampler.py 0.1 > $OUT/$TAG.disk.jsonl 2> $OUT/$TAG.disk.err & DSK=$!
sleep 3
run() {  # run <arm> <extra args...>
  arm=$1; shift
  TICK=
  if [ "$arm" = ticker ]; then $PY -I $W/ext_tick.py & TICK=$!; sleep 1; fi
  caffeinate -is $PY $W/ds_layers.py 10 --tokens 64 --passes 3 --cache-gb 8 --arm $arm --repo $REPO --engram-cache $OUT/engram-decode.npz --engram-missing error "$@" >> $OUT/$TAG.jsonl 2>> $OUT/$TAG.err
  rc=$?
  [ -n "$TICK" ] && kill $TICK 2>/dev/null
  echo "[$(date '+%H:%M:%S')] $arm exit $rc | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | load $(sysctl -n vm.loadavg) | swap used $(sysctl -n vm.swapusage | awk '{print $6}')" >> $OUT/$TAG.log
  sleep 2
}
run plain
run ticker
run spec0 --spec-k 0
run gap --gap-ms 200 --gap-every-s 3
run gap --gap-ms 200 --gap-every-s 3
run spec0 --spec-k 0
run ticker
run plain
echo done > $OUT/$TAG.DONE
