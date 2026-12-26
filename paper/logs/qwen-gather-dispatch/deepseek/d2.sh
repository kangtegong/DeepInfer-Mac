#!/bin/bash
# D2: layers 0-9 of DeepSeek-V4.1-Flash on the real weights, one 4,096-token prefill chunk of the repository's README
# and docs, two passes per arm (the first warms the kernels). As is at three cache sizes, and with every launch that
# would miss MLX's batched kernel handed its slot span or its distinct slots (--window, outside the engine).
# d2.sh <tag> <arm:GiB[:window]> ...   Download stopped meanwhile.
W=$WORK; OUT=$W/out; REPO=$REPO
PY=python; DL=83050; G=$PR39
S=$WORK/slow-reads-tools
export PYTHONPATH="$REPO:$REPO/scripts:$HOME/pil"
TAG=$1; shift
kill -STOP $DL 2>/dev/null && echo "[$(date '+%H:%M:%S')] download stopped" >> $OUT/$TAG.log
trap 'kill -CONT $DL 2>/dev/null; kill $SOC $DSK 2>/dev/null; echo "[$(date "+%H:%M:%S")] download continued" >> $OUT/$TAG.log' EXIT
$PY -I $G/scripts/soc_trace.py --interval 0.25 > $OUT/$TAG.soc.jsonl 2> $OUT/$TAG.soc.err & SOC=$!
$PY -I $S/disk_sampler.py 0.1 > $OUT/$TAG.disk.jsonl 2> $OUT/$TAG.disk.err & DSK=$!
sleep 3
for spec in "$@"; do
  arm=${spec%%:*}; rest=${spec#*:}; gb=${rest%%:*}; win=
  case "$rest" in *:window) win=--window;; esac
  caffeinate -is $PY $W/ds_prefill.py 10 --tokens ${TOKENS:-4096} --passes ${PASSES:-2} --cache-gb $gb --arm $arm --repo $REPO --engram-cache $OUT/engram-decode.npz --engram-missing zeros $win >> $OUT/$TAG.jsonl 2>> $OUT/$TAG.err
  rc=$?
  echo "[$(date '+%H:%M:%S')] $arm ${gb} GiB $win exit $rc | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | load $(sysctl -n vm.loadavg) | swap used $(sysctl -n vm.swapusage | awk '{print $6}')" >> $OUT/$TAG.log
  sleep 2
done
echo done > $OUT/$TAG.DONE
