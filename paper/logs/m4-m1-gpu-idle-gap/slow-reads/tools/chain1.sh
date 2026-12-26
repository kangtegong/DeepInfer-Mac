#!/bin/bash
# chain1.sh <tag1> <tag2> ...   Instrumented M4-alone runs back to back with the model download stopped, then continued.
W=$WORK; DL=83050
kill -STOP $DL 2>/dev/null && echo "$(date +%H:%M:%S) download stopped" >> $W/out/run.log
trap 'kill -CONT $DL 2>/dev/null; echo "$(date +%H:%M:%S) download continued" >> $W/out/run.log' EXIT
sleep 5
for t in "$@"; do $W/slow_run.sh $t 64; sleep 3; done
echo "$(date +%H:%M:%S) CHAIN DONE $*" >> $W/out/run.log
