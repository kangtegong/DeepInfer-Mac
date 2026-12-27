#!/bin/bash
# Board power and decode speed with DEEPINFER_KEEP_WARM unset and set to 1, one fresh process per arm.
# Every arm starts after the same rest, runs the same six prompts for the same timed length, and the two
# passes use the two orders.   Usage: kw33.sh <pass name> "<arms in order: off tick>"
NAME="$1"; ORDER="$2"; CACHE=9; TOKENS=256; TIMED=300; REST=180
OUT=$HOME/deepinfer-m1/results/kw33; REPO=$HOME/deepinfer-m1/DeepInfer-Mac-keepwarm; SLAB=$HOME/models/qwen3-30b-a3b-slab
BASE=$HOME/deepinfer-m1/DeepInfer-Mac; PY=$BASE/.venv/bin/python
export PYTHONPATH="$REPO:$REPO/scripts"
mkdir -p $OUT; rm -f $OUT/$NAME.DONE
cd $REPO || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $* | swap used $(sysctl -n vm.swapusage | awk '{print $6}') | load $(sysctl -n vm.loadavg) | $(pmset -g batt | head -1 | sed "s/Now drawing from //; s/'//g") | thermal $(pmset -g therm 2>/dev/null | grep -c 'No thermal warning level has been recorded') of 1 clear" >> $OUT/$NAME.log; }
busy() {  # CPU share of everything that runs beside the measurement, every 15 s; only these names are kept
  while true; do
    ps -Ao pcpu,comm -r | awk -v ts="$(date +%s)" 'NR>1 { cmd=$0; sub(/^ *[0-9.]+ +/, "", cmd); m=split(cmd, a, "/"); name=a[m];
      if (name ~ /^[Pp]ython/) name="python"; else if (name!="mediaanalysisd" && name!="spotlightknowledged" && name!="mds_stores") name="other";
      s[name]+=$1 } END { printf "{\"ts\": %s", ts; for (k in s) printf ", \"%s\": %.1f", k, s[k]; print "}" }' >> $OUT/busy-$NAME.jsonl
    sleep 15
  done
}
$PY $BASE/scripts/sys_telemetry.py $OUT/telemetry-$NAME.jsonl 5 > /dev/null 2>&1 &
TEL=$!
busy &
BUSY=$!
log "start $NAME cache $CACHE order [$ORDER] tokens $TOKENS timed $TIMED rest $REST engine $(md5 -q $REPO/deepinfer_mac/cpu_warm.py)"
for arm in $ORDER; do
  sleep $REST
  log "arm $arm begin"
  if [ "$arm" = tick ]; then
    DEEPINFER_KEEP_WARM=1 $PY experiments/kw_power.py $SLAB --cache $CACHE --tokens $TOKENS --timed-s $TIMED --arm $NAME-$arm >> $OUT/$NAME-$arm.jsonl 2>> $OUT/$NAME.err
  else
    env -u DEEPINFER_KEEP_WARM $PY experiments/kw_power.py $SLAB --cache $CACHE --tokens $TOKENS --timed-s $TIMED --arm $NAME-$arm >> $OUT/$NAME-$arm.jsonl 2>> $OUT/$NAME.err
  fi
  log "arm $arm exit $?"
done
sleep 70   # one more update of the PMU's one-minute accumulator after the last arm
kill $TEL $BUSY 2>/dev/null; wait $TEL $BUSY 2>/dev/null
log "end"
touch $OUT/$NAME.DONE
