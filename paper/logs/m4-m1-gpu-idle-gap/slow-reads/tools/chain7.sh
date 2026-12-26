#!/bin/bash
# Model-free reader on the wide span only (seven DeepSeek expert files, 36 GB), four more runs back to back: the span
# had no slow second in its first 34 passes; the two 16 GB spans had their first at 76 to 95 passes. Download stopped.
W=$WORK; DL=83050
DS=$HOME/models/dsv41-mac/experts
kill -STOP $DL 2>/dev/null && echo "$(date +%H:%M:%S) download stopped" >> $W/out/run.log
trap 'kill -CONT $DL 2>/dev/null; echo "$(date +%H:%M:%S) download continued" >> $W/out/run.log' EXIT
sleep 5
for t in p19-wide p20-wide p21-wide p22-wide; do
  $W/probe_run.sh $t 180 1.0 0 $DS/L03.bin $DS/L04.bin $DS/L05.bin $DS/L06.bin $DS/L07.bin $DS/L08.bin $DS/L09.bin; sleep 5
done
echo "$(date +%H:%M:%S) CHAIN7 DONE" >> $W/out/run.log
