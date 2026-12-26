#!/bin/bash
# D5: as d4.sh (probe:<helper>, qwen-nogap:<helper>, qwen-gap:<helper>), and
#     (3) the engine of PR #41 on the M4 alone (Qwen3-30B, 256 rows, 0.6 GiB slab, 24 steps) as is and with
#         DEEPINFER_QWEN_GATHER_WINDOW=1, beside a helper (win-off:<helper>, win-on:<helper>).
W=$WORK; OUT=$W/out
PY=python; DL=83050; G=$PR39; GW=$HOME/deepinfer-mac-gatherwin
TAG=${1:-d4}; shift
kill -STOP $DL 2>/dev/null && echo "[$(date '+%H:%M:%S')] download stopped" >> $OUT/$TAG.log
trap 'kill -CONT $DL 2>/dev/null; kill $SOC $H 2>/dev/null; echo "[$(date "+%H:%M:%S")] download continued" >> $OUT/$TAG.log' EXIT
$PY -I $G/scripts/soc_trace.py --interval 0.25 > $OUT/$TAG.soc.jsonl 2> $OUT/$TAG.soc.err & SOC=$!
sleep 2
helper() {  # helper <kind> ; sets H
  H=
  case "$1" in
    none) ;;
    spin) $PY -I $W/ext_helper2.py spin $OUT/$TAG.helpers.jsonl & H=$!;;
    spin-bg) taskpolicy -b $PY -I $W/ext_helper2.py spin $OUT/$TAG.helpers.jsonl & H=$!;;
    sleep-bg) taskpolicy -b $PY -I $W/ext_helper2.py sleep $OUT/$TAG.helpers.jsonl & H=$!;;
    sleep*) us=${1#sleep}; $PY -I $W/ext_helper2.py sleep $OUT/$TAG.helpers.jsonl ${us:-20} & H=$!;;
  esac
  [ -n "$H" ] && sleep 1
}
for spec in "$@"; do
  what=${spec%%:*}; kind=${spec#*:}
  helper $kind
  case "$what" in
    probe)
      (cd $G && caffeinate -is $PY -I scripts/bench_gpu_idle_gap.py --patterns ${PATTERN:-io8} --seconds 40 --cool-s 15 --out $OUT/$TAG.probe-$kind.json) >> $OUT/$TAG.probe.txt 2>> $OUT/$TAG.err; rc=$?;;
    qwen-nogap|qwen-gap)
      n=$(ls $OUT/$TAG.$what-$kind-*.log 2>/dev/null | wc -l | tr -d ' ')
      gap=; [ "$what" = qwen-gap ] && gap=200
      (cd $G && PYTHONPATH="$G:$G/scripts" PIPE_GPU_IDLE_GAP_MS=$gap PIPE_GPU_IDLE_GAP_EVERY_S=3 PIPE_TEMP=0 MESH_DIRECT= caffeinate -is $PY -u scripts/qwen_slab_engine.py single $HOME/models/qwen3-30b-a3b-slab --rows 256 --prompts 16 --cache-gb 0.6 --steps ${STEPS:-64} 2>&1 \
        | perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf "%.3f %s", time, $_' > $OUT/$TAG.$what-$kind-$n.log; exit ${PIPESTATUS[0]}); rc=$?;;
    win-off|win-on)
      n=$(ls $OUT/$TAG.$what-$kind-*.log 2>/dev/null | wc -l | tr -d ' ')
      win=; [ "$what" = win-on ] && win=1
      (cd $GW && PYTHONPATH="$GW:$GW/scripts" DEEPINFER_QWEN_GATHER_WINDOW=$win PIPE_TEMP=0 MESH_DIRECT= caffeinate -is $PY -u scripts/qwen_slab_engine.py single $HOME/models/qwen3-30b-a3b-slab --rows 256 --prompts 16 --cache-gb ${WIN_CACHE:-0.6} --steps ${WIN_STEPS:-24} 2>&1 \
        | perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf "%.3f %s", time, $_' > $OUT/$TAG.$what-$kind-$n.log; exit ${PIPESTATUS[0]}); rc=$?;;
  esac
  [ -n "$H" ] && { kill $H 2>/dev/null; wait $H 2>/dev/null; }
  echo "[$(date '+%H:%M:%S')] $what $kind exit $rc | load $(sysctl -n vm.loadavg)" >> $OUT/$TAG.log
  sleep 2
done
echo done > $OUT/$TAG.DONE
