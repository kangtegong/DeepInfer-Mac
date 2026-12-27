#!/bin/bash
# The M4 alone, 256 rows, 24 steps, greedy, the option on with every gather evaluated alone: the counts per decode step.
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=$HERE/m4; mkdir -p $OUT
REPO=$REPO; PY=python; SLAB=$HOME/models/qwen3-30b-a3b-slab
export PYTHONPATH="$REPO:$REPO/scripts:$PIL"
rm -f $OUT/STEPS.DONE
for spec in S01:0.6 S02:4.0; do
  id=${spec%%:*}; cache=${spec#*:}; name="$id-timed-c$cache"
  echo "[$(date '+%H:%M:%S')] $name load $(sysctl -n vm.loadavg)" >> $OUT/run.log
  PIPE_TEMP=0 WINDOW_COUNT_TIME=1 DEEPINFER_QWEN_GATHER_WINDOW=1 PIPE_TOKEN_DUMP=$OUT/$name.npz caffeinate -is $PY -u $HERE/window_count.py $REPO single $SLAB --rows 256 --prompts 16 --steps 24 --cache-gb $cache > $OUT/$name.log 2> $OUT/$name.err
  echo "[$(date '+%H:%M:%S')] $name exit $?" >> $OUT/run.log
  sleep 20
done
touch $OUT/STEPS.DONE
