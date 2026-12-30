#!/bin/bash
# usage: bench/gpurun.sh <timeout-seconds> <log-name> <command...>
# Runs one GPU command with a timeout, logs temperatures, then checks the kernel log.
# Above 85 C on any sensor (edge, junction, memory) the job is stopped until all are at 70 C; bench.py marks results with a pause.
# On a GPU fault it creates logs/GPU_STOP; while that file exists no GPU command runs.
cd "$(dirname "$0")/.." || exit 1
STOP=logs/GPU_STOP
[ -e $STOP ] && { echo "GPU work is stopped, see $STOP"; exit 99; }
ulimit -c 0   # no core dumps: a crashed engine holds 50 GB, the dump once took 60 GB of the disk
tmo=$1; name=$2; shift 2
log=logs/$name.log
since=$(date '+%Y-%m-%d %H:%M:%S')
# the card numbers change between boots: find the Vega by vendor and size
D=; for c in /sys/class/drm/card[0-9]; do [ "$(cat $c/device/vendor 2>/dev/null)" = 0x1002 ] && [ "$(cat $c/device/mem_info_vram_total 2>/dev/null || echo 0)" -gt 8000000000 ] && D=$c/device; done
[ -n "$D" ] || { echo "no Vega found, no GPU work"; exit 97; }
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json   # only the Vega, never the GTX 960
LIMIT=85; RESUME=70   # degrees C. LIMIT is the rule of the brief and holds for every sensor of the card
kids(){ local p; for p in $(pgrep -P "$1"); do echo "$p"; kids "$p"; done; }
T1=$(echo $D/hwmon/hwmon*/temp1_input)
sensors(){ local a b c; a=$(cat $T1) && b=$(cat ${T1/temp1/temp2}) && c=$(cat ${T1/temp1/temp3}) && [ "$a" -gt 0 ] && [ "$b" -gt 0 ] && [ "$c" -gt 0 ] || return 1; e=$((a/1000)); j=$((b/1000)); m=$((c/1000)); }
sensors || { echo "cannot read the temperatures of the Vega, no GPU work"; exit 97; }
over(){ [ $e -gt $1 ] || [ $j -gt $1 ] || [ $m -gt $1 ]; }
( while sleep ${TEMP_S:-2}; do
    if ! sensors; then
      echo "SENSOR FAILED $(date +%s)"; kill -INT $(kids $(pgrep -P $$ -x timeout)); continue
    fi
    c=0; for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = zenpower ] && t=$(cat $h/temp1_input) && [ "$t" -gt $c ] && c=$t; done
    echo "$(date +%T) edge=$e junction=$j mem=$m cpu_tdie=$((c/1000)) vram_mib=$(($(cat $D/mem_info_vram_used)/1048576)) gtt_mib=$(($(cat $D/mem_info_gtt_used)/1048576)) busy=$(cat $D/gpu_busy_percent)"
    if over $LIMIT; then
      t=$(pgrep -P $$ -x timeout); k=$(kids $t); kill -STOP $k; echo "PAUSED $(date +%s) edge=$e junction=$j mem=$m"
      while sleep 2; do sensors && ! over $RESUME && break; done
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
