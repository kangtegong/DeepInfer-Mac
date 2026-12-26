#!/bin/bash
# PR #33 on a base M4: the shipped driver at 9 and 4 GiB with DEEPINFER_KEEP_WARM unset, tick and 1 (reads), each arm
# twice in mirrored order, then kw_power.py at 9 GiB (unset, tick; two mirrored passes) beside the SoC trace.
# The model download on this Mac is stopped for the length of the run and continued at the end.
W=$HOME/m4engine
OUT=$W/out; REPO=$HOME/DeepInfer-Mac-keepwarm; SLAB=$HOME/models/qwen3-30b-a3b-slab
PY=$HOME/DeepInfer-Mac/.venv/bin/python; DL=83050
export PYTHONPATH="$REPO:$REPO/scripts"
mkdir -p "$OUT"; rm -f "$OUT"/m4.DONE
cd "$REPO" || exit 1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $* | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg) | input idle $(ioreg -c IOHIDSystem | awk '/HIDIdleTime/ {print int($NF/1000000000); exit}') s" >> "$OUT/m4.log"; }
kill -STOP $DL 2>/dev/null && say "download stopped"
trap 'kill -CONT $DL 2>/dev/null; say "download continued"' EXIT
say "start | head $(git rev-parse --short HEAD) | cpu_warm.py $(shasum deepinfer_mac/cpu_warm.py | cut -c1-12) | $(sw_vers -productVersion) | $(sysctl -n hw.model)"
run() { g=$1; arm=$2; rep=$3; f="$OUT/c$g-$arm-r$rep.jsonl"
  case $arm in
    off)  env -u DEEPINFER_KEEP_WARM "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache $g > "$f" 2>> "$OUT/m4.err";;
    tick) DEEPINFER_KEEP_WARM=tick "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache $g > "$f" 2>> "$OUT/m4.err";;
    read) DEEPINFER_KEEP_WARM=1 "$PY" experiments/qwen_ssd_decode_ab.py "$SLAB" --cache $g > "$f" 2>> "$OUT/m4.err";;
  esac
  say "c$g $arm r$rep exit $?"; }
for g in 9 4; do for arm in off tick read; do run $g $arm 1; done; done
for g in 4 9; do for arm in read tick off; do run $g $arm 2; done; done
say "driver part done"
"$PY" -I "$HOME/DeepInfer-Mac-gpuclock/scripts/soc_trace.py" --interval 0.5 > "$OUT/soc.jsonl" 2> "$OUT/soc.err" &
TR=$!
pw() { name=$1; arm=$2; case $arm in off) KW=0;; tick) KW=tick;; esac
  DEEPINFER_KEEP_WARM=$KW "$PY" "$W/kw_power.py" "$SLAB" --cache 9 --tokens 128 --timed-s 60 --arm $name-$arm >> "$OUT/$name-$arm.jsonl" 2>> "$OUT/m4.err"
  say "kw_power $name $arm exit $?"; sleep 10; }
pw p1 off; pw p1 tick; pw p2 tick; pw p2 off
kill $TR 2>/dev/null; wait $TR 2>/dev/null
say "end"; echo done > "$OUT/m4.DONE"
