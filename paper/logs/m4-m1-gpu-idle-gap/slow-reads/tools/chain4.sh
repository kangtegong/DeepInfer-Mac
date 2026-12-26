#!/bin/bash
# Model-free reader, alternating: the Qwen expert files as they have been read all week, and a copy of the same bytes
# written 04:12 today. Download stopped meanwhile.
W=$WORK; DL=83050
Q=$HOME/models/qwen3-30b-a3b-slab/experts; C=$W/copy
kill -STOP $DL 2>/dev/null && echo "$(date +%H:%M:%S) download stopped" >> $W/out/run.log
trap 'kill -CONT $DL 2>/dev/null; echo "$(date +%H:%M:%S) download continued" >> $W/out/run.log' EXIT
sleep 5
$W/probe_run.sh p7-orig 180 1.0 0 $Q/L*.bin; sleep 5
$W/probe_run.sh p8-copy 180 1.0 0 $C/L*.bin; sleep 5
$W/probe_run.sh p9-orig 180 1.0 0 $Q/L*.bin; sleep 5
$W/probe_run.sh p10-copy 180 1.0 0 $C/L*.bin
echo "$(date +%H:%M:%S) CHAIN4 DONE" >> $W/out/run.log
