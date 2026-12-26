#!/bin/bash
# D10: as d6.sh with the probe length in SECS. D6: as d4.sh, with the model download (six worker threads, about 10 MB/s) left running beside it. (1) the pacing probe of d3.sh beside a helper that sleeps <N> microseconds at a time (probe:sleepN);
#     (2) PR #39's long setting on the M4 alone (Qwen3-30B, 256 rows, 0.6 GiB slab, 64 steps) with no gap, with one
#         200 ms gap per 3 s, and with no gap beside a helper (qwen-nogap:<helper>, qwen-gap:<helper>).
W=$WORK; OUT=$W/out
PY=python; DL=83050; G=$PR39
TAG=${1:-d4}; shift
echo "[$(date "+%H:%M:%S")] download left running: $(tail -n 1 $HOME/deepinfer-mac/experiments/results/m1-16gb/drafts/deepseek/convert.log | cut -c1-90)" >> $OUT/$TAG.log
trap 'kill $SOC $H 2>/dev/null' EXIT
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
      (cd $G && caffeinate -is $PY -I scripts/bench_gpu_idle_gap.py --patterns ${PATTERN:-io8} --seconds ${SECS:-40} --cool-s 15 --out $OUT/$TAG.probe-$kind.json) >> $OUT/$TAG.probe.txt 2>> $OUT/$TAG.err; rc=$?;;
    qwen-nogap|qwen-gap)
      n=$(ls $OUT/$TAG.$what-$kind-*.log 2>/dev/null | wc -l | tr -d ' ')
      gap=; [ "$what" = qwen-gap ] && gap=200
      (cd $G && PYTHONPATH="$G:$G/scripts" PIPE_GPU_IDLE_GAP_MS=$gap PIPE_GPU_IDLE_GAP_EVERY_S=3 PIPE_TEMP=0 MESH_DIRECT= caffeinate -is $PY -u scripts/qwen_slab_engine.py single $HOME/models/qwen3-30b-a3b-slab --rows 256 --prompts 16 --cache-gb 0.6 --steps ${STEPS:-64} 2>&1 \
        | perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf "%.3f %s", time, $_' > $OUT/$TAG.$what-$kind-$n.log; exit ${PIPESTATUS[0]}); rc=$?;;
  esac
  [ -n "$H" ] && { kill $H 2>/dev/null; wait $H 2>/dev/null; }
  echo "[$(date '+%H:%M:%S')] $what $kind exit $rc | load $(sysctl -n vm.loadavg)" >> $OUT/$TAG.log
  sleep 2
done
echo done > $OUT/$TAG.DONE
