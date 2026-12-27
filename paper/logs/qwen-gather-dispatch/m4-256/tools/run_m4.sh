#!/bin/bash
# The M4 alone, 256 rows, 24 steps, greedy (PIPE_TEMP=0): as is and with the option, at 0.6 and 4 GiB, each twice in mirrored order.
# The option's runs go through window_count.py; every run dumps its tokens.
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT=$HERE/m4; mkdir -p $OUT
REPO=$REPO; PY=python; SLAB=$HOME/models/qwen3-30b-a3b-slab
export PYTHONPATH="$REPO:$REPO/scripts:$PIL"
run() {  # <id> <on|off|timed> <cache>
  local id=$1 mode=$2 cache=$3 name="$1-$2-c$3"
  echo "[$(date '+%H:%M:%S')] $name load $(sysctl -n vm.loadavg)" >> $OUT/run.log
  if [ $mode = timed ]; then
    PIPE_TEMP=0 WINDOW_COUNT_TIME=1 DEEPINFER_QWEN_GATHER_WINDOW=1 PIPE_TOKEN_DUMP=$OUT/$name.npz caffeinate -is $PY -u $HERE/window_count.py $REPO single $SLAB --rows 256 --prompts 16 --steps 24 --cache-gb $cache > $OUT/$name.log 2> $OUT/$name.err
  elif [ $mode = on ]; then
    PIPE_TEMP=0 DEEPINFER_QWEN_GATHER_WINDOW=1 PIPE_TOKEN_DUMP=$OUT/$name.npz caffeinate -is $PY -u $HERE/window_count.py $REPO single $SLAB --rows 256 --prompts 16 --steps 24 --cache-gb $cache > $OUT/$name.log 2> $OUT/$name.err
  else
    env -u DEEPINFER_QWEN_GATHER_WINDOW PIPE_TEMP=0 PIPE_TOKEN_DUMP=$OUT/$name.npz caffeinate -is $PY -u $HERE/window_count.py $REPO single $SLAB --rows 256 --prompts 16 --steps 24 --cache-gb $cache > $OUT/$name.log 2> $OUT/$name.err
  fi
  echo "[$(date '+%H:%M:%S')] $name exit $?" >> $OUT/run.log
  sleep 20
}
run P01 off 0.6; run P02 on 0.6; run P03 on 4.0; run P04 off 4.0
run P05 on 0.6; run P06 off 0.6; run P07 off 4.0; run P08 on 4.0
run T01 timed 0.6; run T02 timed 4.0
touch $OUT/DONE
