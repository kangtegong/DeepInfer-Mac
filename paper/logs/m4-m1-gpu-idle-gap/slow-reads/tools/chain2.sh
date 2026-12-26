#!/bin/bash
# Model-free reader: the Qwen expert files, then three DeepSeek expert files written a few hours ago; download stopped meanwhile.
W=$WORK; DL=83050
Q=$HOME/models/qwen3-30b-a3b-slab/experts; DS=$HOME/models/dsv41-mac/experts
kill -STOP $DL 2>/dev/null && echo "$(date +%H:%M:%S) download stopped" >> $W/out/run.log
trap 'kill -CONT $DL 2>/dev/null; echo "$(date +%H:%M:%S) download continued" >> $W/out/run.log' EXIT
sleep 5
$W/probe_run.sh p1-qwen 180 1.0 0 $Q/L*.bin
sleep 15
$W/probe_run.sh p2-ds 180 1.0 5 $DS/L00.bin $DS/L01.bin $DS/L02.bin
echo "$(date +%H:%M:%S) CHAIN2 DONE" >> $W/out/run.log
