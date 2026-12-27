#!/bin/bash
# Base M1: a short request arriving during a lone 8.3K-token Q8 prefill. The branch's automatic chunk against --prefill-chunk 256, mirrored;
# then the long request alone in both.
OUT=$HOME/deepinfer-m1/results/wait34; SLAB=$HOME/models/qwen3-30b-a3b-slab
TREE=$HOME/deepinfer-m1/DeepInfer-Mac-prefill; PY=$HOME/deepinfer-m1/DeepInfer-Mac/.venv/bin/python
rm -f $OUT/DONE $OUT/wait.jsonl $OUT/run.log $OUT/run.err
export PYTHONPATH="$TREE:$TREE/scripts"; unset DEEPINFER_KEEP_WARM
cd $TREE/experiments || exit 1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1 | cut -d"'" -f2)" >> $OUT/run.log; }
say "start server $(shasum $TREE/deepinfer_mac/qwen_server.py | cut -c1-12)"
for arm in default 256 256 default; do
  extra=""; [ $arm = default ] || extra="--prefill-chunk $arm"
  $PY lone_prefill_wait.py $SLAB --cache 4 --rows 640 $extra --arm $arm >> $OUT/wait.jsonl 2>> $OUT/run.err
  say "done $arm exit $?"; sleep 20
done
for arm in default 256; do
  extra=""; [ $arm = default ] || extra="--prefill-chunk $arm"
  $PY lone_prefill_wait.py $SLAB --cache 4 --rows 640 $extra --no-arrival --arm alone-$arm >> $OUT/wait.jsonl 2>> $OUT/run.err
  say "done alone-$arm exit $?"; sleep 20
done
touch $OUT/DONE
