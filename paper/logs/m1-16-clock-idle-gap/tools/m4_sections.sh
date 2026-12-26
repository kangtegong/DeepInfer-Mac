#!/bin/bash
# decode_sections_op.py on the base M4: the waits for Metal at 9 and 4 GiB, with and without the sleeping helper (m4E.plan).
# The model download on this Mac is stopped for the length of the run and continued at the end.
W=$HOME/m4engine
OUT=$W/out; REPO=$HOME/DeepInfer-Mac-keepwarm; SLAB=$HOME/models/qwen3-30b-a3b-slab
PY=$HOME/DeepInfer-Mac/.venv/bin/python; DL=83050
export PYTHONPATH="$REPO:$REPO/scripts:$REPO/experiments"
cd "$REPO" || exit 1
rm -f "$OUT"/m4E.jsonl "$OUT"/m4E.log "$OUT"/m4E.err "$OUT"/m4E.DONE
kill -STOP $DL 2>/dev/null && echo "[$(date '+%H:%M:%S')] download stopped" >> "$OUT/m4E.log"
trap 'kill -CONT $DL 2>/dev/null; echo "[$(date "+%H:%M:%S")] download continued" >> "$OUT/m4E.log"' EXIT
while read -r how g extra; do
  [ -z "$how" ] && continue
  "$PY" "$W/decode_sections_op.py" "$SLAB" "$g" explain 2 --tag "app-$how" $extra >> "$OUT/m4E.jsonl" 2>> "$OUT/m4E.err"
  rc=$?
  echo "[$(date '+%H:%M:%S')] $how $g $extra exit $rc | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | load $(sysctl -n vm.loadavg) | swap used $(sysctl -n vm.swapusage | awk '{print $6}')" >> "$OUT/m4E.log"
done < "$W/m4E.plan"
echo done > "$OUT/m4E.DONE"
