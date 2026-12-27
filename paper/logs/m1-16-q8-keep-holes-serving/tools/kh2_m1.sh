#!/bin/bash
# Base M1: the 16 -> 12 -> 16 Q8 exchange through the server, DEEPINFER_Q8_KEEP_HOLES unset and 1, mirrored (an export of main 4f81793).
OUT=$HOME/deepinfer-m1/results/kh2; SLAB=$HOME/models/qwen3-30b-a3b-slab
TREE=$HOME/deepinfer-m1/DeepInfer-Mac-main4f; PY=$HOME/deepinfer-m1/DeepInfer-Mac/.venv/bin/python
rm -f $OUT/DONE $OUT/serve.jsonl $OUT/run.log $OUT/run.err
export PYTHONPATH="$TREE:$TREE/scripts"; unset DEEPINFER_KEEP_WARM
cd $TREE || exit 1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1 | cut -d"'" -f2)" >> $OUT/run.log; }
say "start main 4f81793 (export) engine $(shasum scripts/qwen_slab_engine.py | cut -c1-12)"
for arm in off on on off; do
  if [ $arm = on ]; then
    DEEPINFER_Q8_KEEP_HOLES=1 $PY $OUT/q8_keep_holes_serving.py $SLAB --cache 4 --arm $arm >> $OUT/serve.jsonl 2>> $OUT/run.err
  else
    env -u DEEPINFER_Q8_KEEP_HOLES $PY $OUT/q8_keep_holes_serving.py $SLAB --cache 4 --arm $arm >> $OUT/serve.jsonl 2>> $OUT/run.err
  fi
  say "done $arm exit $?"; sleep 20
done
touch $OUT/DONE
