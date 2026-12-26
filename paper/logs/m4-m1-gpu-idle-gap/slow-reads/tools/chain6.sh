#!/bin/bash
# Model-free reader, a control for the read-count explanation. Same reader, same rate, alternating between a small
# span that has been read many times (S) and a wide span that has not (W: seven DeepSeek expert files, whole, 35.8 GB,
# never read by the probe). Download stopped meanwhile.
W=$WORK; DL=83050
DS=$HOME/models/dsv41-mac/experts; C=$W/copy; Q=$HOME/models/qwen3-30b-a3b-slab/experts
kill -STOP $DL 2>/dev/null && echo "$(date +%H:%M:%S) download stopped" >> $W/out/run.log
trap 'kill -CONT $DL 2>/dev/null; echo "$(date +%H:%M:%S) download continued" >> $W/out/run.log' EXIT
sleep 5
$W/probe_run.sh p15-copy 180 1.0 0 $C/L*.bin; sleep 5
$W/probe_run.sh p16-wide 180 1.0 0 $DS/L03.bin $DS/L04.bin $DS/L05.bin $DS/L06.bin $DS/L07.bin $DS/L08.bin $DS/L09.bin; sleep 5
$W/probe_run.sh p17-orig 180 1.0 0 $Q/L*.bin; sleep 5
$W/probe_run.sh p18-wide 180 1.0 0 $DS/L03.bin $DS/L04.bin $DS/L05.bin $DS/L06.bin $DS/L07.bin $DS/L08.bin $DS/L09.bin
echo "$(date +%H:%M:%S) CHAIN6 DONE" >> $W/out/run.log
