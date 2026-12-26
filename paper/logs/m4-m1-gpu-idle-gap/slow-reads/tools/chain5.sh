#!/bin/bash
# Model-free reader, alternating: three DeepSeek expert files (first 5 GiB each, read once before, in p2) and the copy
# of the Qwen expert files (read four times before). Download stopped meanwhile.
W=$WORK; DL=83050
DS=$HOME/models/dsv41-mac/experts; C=$W/copy
kill -STOP $DL 2>/dev/null && echo "$(date +%H:%M:%S) download stopped" >> $W/out/run.log
trap 'kill -CONT $DL 2>/dev/null; echo "$(date +%H:%M:%S) download continued" >> $W/out/run.log' EXIT
sleep 5
$W/probe_run.sh p11-ds 180 1.0 5 $DS/L00.bin $DS/L01.bin $DS/L02.bin; sleep 5
$W/probe_run.sh p12-copy 180 1.0 0 $C/L*.bin; sleep 5
$W/probe_run.sh p13-ds 180 1.0 5 $DS/L00.bin $DS/L01.bin $DS/L02.bin; sleep 5
$W/probe_run.sh p14-copy 180 1.0 0 $C/L*.bin
echo "$(date +%H:%M:%S) CHAIN5 DONE" >> $W/out/run.log
