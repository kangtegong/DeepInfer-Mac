#!/bin/bash
# probe_run.sh <tag> <seconds> <duty> <span GiB> FILE...   The model-free reader beside the SoC trace and the drive counters.
set -u
W=$WORK; OUT=$W/out; PY=$HOME/DeepInfer-Mac/.venv/bin/python
G=$HOME/DeepInfer-Mac
TAG=$1; SEC=$2; DUTY=$3; SPAN=$4; shift 4
$PY -I $G/scripts/soc_trace.py --interval 0.25 > $OUT/$TAG.soc.jsonl 2> $OUT/$TAG.soc.err & SOC=$!
$PY -I $W/disk_sampler.py 0.1 > $OUT/$TAG.disk.jsonl 2> $OUT/$TAG.disk.err & DSK=$!
$PY -I $W/proc_io_sampler.py 1 > $OUT/$TAG.proc.jsonl 2> $OUT/$TAG.proc.err & PIO=$!
sleep 2
echo "$(date +%H:%M:%S) start $TAG seconds=$SEC duty=$DUTY span=$SPAN files=$#" >> $OUT/run.log
caffeinate -is $PY -I $W/ssd_read_probe.py --seconds $SEC --duty $DUTY --span-gib $SPAN --out $OUT/$TAG.reads.txt "$@" > $OUT/$TAG.log 2>&1
RC=$?
sleep 2
kill $SOC $DSK $PIO 2>/dev/null; wait 2>/dev/null
echo "$(date +%H:%M:%S) done  $TAG rc=$RC reads=$(wc -l < $OUT/$TAG.reads.txt)" >> $OUT/run.log
