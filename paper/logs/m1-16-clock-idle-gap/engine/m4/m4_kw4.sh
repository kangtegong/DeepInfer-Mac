#!/bin/bash
# PR #33 on a base M4, second part: kw_power.py at 4 GiB (unset, tick; two mirrored passes) beside the SoC trace.
# The model download on this Mac is stopped for the length of the run and continued at the end.
W=$HOME/m4engine
OUT=$W/out; REPO=$HOME/DeepInfer-Mac-keepwarm; SLAB=$HOME/models/qwen3-30b-a3b-slab
PY=$HOME/DeepInfer-Mac/.venv/bin/python; DL=83050
export PYTHONPATH="$REPO:$REPO/scripts:$REPO/experiments"
cd "$REPO" || exit 1
rm -f "$OUT"/q?-*.jsonl "$OUT"/kw4.DONE
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg) | input idle $(ioreg -c IOHIDSystem | awk '/HIDIdleTime/ {print int($NF/1000000000); exit}') s" >> "$OUT/m4.log"; }
kill -STOP $DL 2>/dev/null && say "download stopped"
trap 'kill -CONT $DL 2>/dev/null; say "download continued"' EXIT
"$PY" -I $HOME/DeepInfer-Mac-gpuclock/scripts/soc_trace.py --interval 0.5 > "$OUT/soc4.jsonl" 2> "$OUT/soc4.err" &
TR=$!
pw() { name=$1; arm=$2; case $arm in off) KW=0;; tick) KW=tick;; esac
  DEEPINFER_KEEP_WARM=$KW "$PY" "$W/kw_power.py" "$SLAB" --cache 4 --tokens 64 --timed-s 60 --arm $name-$arm >> "$OUT/$name-$arm.jsonl" 2>> "$OUT/kw.err"
  say "kw_power $name $arm exit $?"; sleep 10; }
pw q1 off; pw q1 tick; pw q2 tick; pw q2 off
kill $TR 2>/dev/null; wait $TR 2>/dev/null
say "kw end"; echo done > "$OUT/kw.DONE"
