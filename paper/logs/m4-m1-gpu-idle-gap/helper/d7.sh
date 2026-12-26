#!/bin/bash
# D7: layers 0-9 of DeepSeek-V4.1-Flash on the real weights on the M4, batch-1 decode of the first 16 tokens of the
# fixed text, six passes per arm: after the first pass every routed expert is in the 8 GiB cache and decode reads nothing.
#   plain   nothing beside the engine
#   tick    the helper of PR #33 (deepinfer_mac/cpu_warm.py, KeepWarm(tick=True)) around the model module's np.array
#   sleep   a second process that only sleeps 20 us at a time
#   always  a thread of the engine process that sleeps 20 us at a time for the whole run
# d7.sh <tag> <arm>...   Download stopped meanwhile.
W=$WORK; OUT=$W/out; REPO=$REPO
PY=python; DL=83050; G=$PR39
export PYTHONPATH="$REPO:$REPO/scripts:$HOME/pil"
TAG=${1:-d7}; shift
kill -STOP $DL 2>/dev/null && echo "[$(date '+%H:%M:%S')] download stopped" >> $OUT/$TAG.log
trap 'kill -CONT $DL 2>/dev/null; kill $SOC $H 2>/dev/null; echo "[$(date "+%H:%M:%S")] download continued" >> $OUT/$TAG.log' EXIT
$PY -I $G/scripts/soc_trace.py --interval 0.25 > $OUT/$TAG.soc.jsonl 2> $OUT/$TAG.soc.err & SOC=$!
sleep 3
for spec in "$@"; do
  arm=${spec%%:*}; extra=; case "$spec" in *:spec0) extra="--spec-k 0";; esac
  H=
  case "$arm" in
    sleep) $PY -I $W/ext_helper2.py sleep $OUT/$TAG.helpers.jsonl & H=$!; sleep 1;;
    tick) extra="$extra --keep-warm tick --keep-warm-module $W/cpu_warm.py";;
    always) extra="$extra --keep-warm always";;
  esac
  caffeinate -is $PY $W/ds_layers.py ${LAYERS:-10} --tokens ${TOKENS:-16} --passes ${PASSES:-6} --cache-gb ${CACHE:-8} --arm $spec --repo $REPO --engram-cache $OUT/engram-decode.npz --engram-missing error $extra >> $OUT/$TAG.jsonl 2>> $OUT/$TAG.err
  rc=$?
  [ -n "$H" ] && { kill $H 2>/dev/null; wait $H 2>/dev/null; }
  echo "[$(date '+%H:%M:%S')] $spec exit $rc | load $(sysctl -n vm.loadavg) | swap used $(sysctl -n vm.swapusage | awk '{print $6}')" >> $OUT/$TAG.log
  sleep 2
done
echo done > $OUT/$TAG.DONE
