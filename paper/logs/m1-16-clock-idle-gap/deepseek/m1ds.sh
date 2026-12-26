#!/bin/bash
# On the base M1: layers 0-2 of DeepSeek-V4.1-Flash on the real weights (engine cfabcb3, not changed), batch-1 decode
# of the same fixed 64-token text, three passes per arm. m1ds.sh <tag> <arm>[:spec0] ...
#   plain   nothing beside the engine
#   tick    the helper of PR #33 (deepinfer_mac/cpu_warm.py, KeepWarm(tick=True)) around the model module's np.array
#   sleep   a second process that only sleeps 20 us at a time
#   :spec0  with the speculative expert reads off (MoE.SPEC_K = 0)
W=$HOME/deepinfer-m1/results/dsreal; OUT=$W/out; REPO=$HOME/deepinfer-m1/DeepInfer-Mac; PY=$REPO/.venv/bin/python
mkdir -p $OUT; TAG=${1:-m1}; shift
export PYTHONPATH="$REPO:$REPO/scripts"
$PY -I $W/soc_trace.py --interval 0.25 > $OUT/$TAG.soc.jsonl 2> $OUT/$TAG.soc.err & SOC=$!
trap 'kill $SOC $H 2>/dev/null' EXIT
sleep 3
for spec in "$@"; do
  arm=${spec%%:*}; extra=; case "$spec" in *:spec0) extra="--spec-k 0";; esac
  H=
  case "$arm" in
    sleep) $PY -I $W/ext_helper2.py sleep $OUT/$TAG.helpers.jsonl & H=$!; sleep 1;;
    tick) extra="$extra --keep-warm tick --keep-warm-module $W/cpu_warm.py";;
  esac
  caffeinate -is $PY $W/ds_layers.py ${LAYERS:-3} --tokens ${TOKENS:-64} --passes ${PASSES:-3} --cache-gb ${CACHE:-4} --arm $spec --repo $REPO --engram-cache $W/engram-decode.npz --engram-missing ${ENGRAM:-error} --no-reference $extra >> $OUT/$TAG.jsonl 2>> $OUT/$TAG.err
  rc=$?
  [ -n "$H" ] && { kill $H 2>/dev/null; wait $H 2>/dev/null; }
  batt=$(pmset -g batt | head -1 | sed -e 's/Now drawing from //' | tr -d "'")
  busy=$(ps -Ao pcpu,comm -r | sed -n '2,4p' | awk '{n=split($2,a,"/"); printf "%s:%s ", $1, a[n]}')
  echo "[$(date '+%H:%M:%S')] $spec exit $rc | $batt | load $(sysctl -n vm.loadavg) | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | busiest: $busy" >> $OUT/$TAG.log
  sleep 2
done
echo done > $OUT/$TAG.DONE
