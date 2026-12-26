#!/bin/bash
# slow_run.sh <tag> <steps>   One M4-alone engine run of PR #39's long setting (256 rows, 0.6 GiB slab, one 200 ms gap per
# EVERY_S, default 3 s) with every preadv of the engine logged, beside the SoC trace, the drive counters, vm_stat and the busiest processes.
set -u
W=$WORK; OUT=$W/out; mkdir -p $OUT
G=$HOME/DeepInfer-Mac; PY=$HOME/DeepInfer-Mac/.venv/bin/python
TAG=$1; STEPS=${2:-64}
cd $G || exit 1
export PYTHONPATH="$G:$G/scripts"
$PY -I $G/scripts/soc_trace.py --interval 0.25 > $OUT/$TAG.soc.jsonl 2> $OUT/$TAG.soc.err & SOC=$!
$PY -I $W/disk_sampler.py 0.1 > $OUT/$TAG.disk.jsonl 2> $OUT/$TAG.disk.err & DSK=$!
$PY -I $W/proc_io_sampler.py 1 > $OUT/$TAG.proc.jsonl 2> $OUT/$TAG.proc.err & PIO=$!
( vm_stat 1 | perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf "%.3f %s", time, $_' > $OUT/$TAG.vm.txt ) & VM=$!
( while true; do printf "%s " "$(perl -MTime::HiRes=time -e 'printf "%.3f", time')"; ps -Ao pcpu,comm -r | sed -n '2,7p' | awk '{n=split($2,a,"/"); printf "%s:%s ", $1, a[n]}'; echo; sleep 1; done > $OUT/$TAG.ps.txt ) & PSL=$!
sleep 2
echo "$(date +%H:%M:%S) start $TAG steps=$STEPS head=$(git rev-parse --short HEAD)" >> $OUT/run.log
IO_TRACE_OUT=$OUT/$TAG.reads.txt PIPE_GPU_IDLE_GAP_MS=200 PIPE_GPU_IDLE_GAP_EVERY_S=${EVERY_S:-3} PIPE_TEMP=0 MESH_DIRECT= caffeinate -is $PY -u $W/io_trace_run.py scripts/qwen_slab_engine.py single $HOME/models/qwen3-30b-a3b-slab --rows 256 --prompts 16 --cache-gb 0.6 --steps $STEPS 2>&1 \
  | perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf "%.3f %s", time, $_' > $OUT/$TAG.log
RC=${PIPESTATUS[0]}
sleep 2
kill $SOC $DSK $PSL $PIO 2>/dev/null; pkill -P $VM 2>/dev/null; kill $VM 2>/dev/null
wait 2>/dev/null
echo "$(date +%H:%M:%S) done  $TAG rc=$RC steps=$(grep -c 'step' $OUT/$TAG.log) reads=$(wc -l < $OUT/$TAG.reads.txt)" >> $OUT/run.log
tail -1 $OUT/run.log
