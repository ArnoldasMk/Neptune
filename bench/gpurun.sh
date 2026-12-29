#!/bin/bash
# usage: bench/gpurun.sh <timeout-seconds> <log-name> <command...>
# Runs one GPU command with a timeout, logs temperatures, then checks the kernel log.
# Above 85 C on any sensor (edge, junction, memory) the job is stopped until all are at 70 C; bench.py marks results with a pause.
# On a GPU fault it creates logs/GPU_STOP; while that file exists no GPU command runs.
cd "$(dirname "$0")/.." || exit 1
STOP=logs/GPU_STOP
[ -e $STOP ] && { echo "GPU work is stopped, see $STOP"; exit 99; }
tmo=$1; name=$2; shift 2
log=logs/$name.log
since=$(date '+%Y-%m-%d %H:%M:%S')
D=/sys/class/drm/card1/device
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json   # only the Vega, never the GTX 960
LIMIT=85; RESUME=70   # degrees C. LIMIT is the rule of the brief and holds for every sensor of the card
kids(){ local p; for p in $(pgrep -P "$1"); do echo "$p"; kids "$p"; done; }
sensors(){ e=$(($(cat $D/hwmon/hwmon*/temp1_input)/1000)); j=$(($(cat $D/hwmon/hwmon*/temp2_input)/1000)); m=$(($(cat $D/hwmon/hwmon*/temp3_input)/1000)); }
over(){ [ $e -gt $1 ] || [ $j -gt $1 ] || [ $m -gt $1 ]; }
( while sleep 2; do
    sensors 2>/dev/null
    c=0; for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = zenpower ] && t=$(cat $h/temp1_input) && [ "$t" -gt $c ] && c=$t; done
    echo "$(date +%T) edge=$e junction=$j mem=$m cpu_tdie=$((c/1000)) vram_mib=$(($(cat $D/mem_info_vram_used)/1048576)) busy=$(cat $D/gpu_busy_percent)"
    if over $LIMIT; then
      t=$(pgrep -P $$ -x timeout); k=$(kids $t); kill -STOP $k; echo "PAUSED $(date +%s) edge=$e junction=$j mem=$m"
      while sleep 2; do sensors; over $RESUME || break; done
      kill -CONT $k; echo "RESUMED $(date +%s) edge=$e junction=$j mem=$m"
    fi
  done >> "logs/$name.temps" ) & W=$!
echo "### $(date '+%F %T') $*" >> "$log"
timeout -k 20 "$tmo" "$@" >> "$log" 2>&1; rc=$?
kill $W 2>/dev/null; pkill -CONT -P $$ 2>/dev/null; wait $W 2>/dev/null
echo "### exit $rc $(date '+%F %T')" >> "$log"
bad=$(journalctl _TRANSPORT=kernel --since "$since" --no-pager 2>/dev/null | grep -iE 'ring .*timeout|GPU reset|page fault|device wedged|VRAM is lost')
if [ -n "$bad" ] || grep -qiE 'device ?lost|ErrorDeviceLost|DEVICE_LOST' <(sed -n "/### ${since}/,\$p" "$log"); then
  { echo "$(date '+%F %T') after: $*"; echo "exit $rc"; journalctl _TRANSPORT=kernel --since "$since" --no-pager; } > $STOP
  echo "GPU FAULT, GPU work stopped for the night:"; head -20 $STOP; exit 98
fi
exit $rc
