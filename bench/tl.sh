#!/bin/bash
# usage: bench/tl.sh <name> <tree> [K=V ...] [-- server args]    3 x 64 tokens at 120K with the timeline: speed and where the time goes
cd "$(dirname "$0")/.." || exit 1
n=$1 t=$2; shift 2; e=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do e+=("$1"); shift; done; shift
rm -f logs/$n.log; SHARE=${SHARE:-0.98} TMO=600 bench/drun.sh $n $t --load ${SLOT:-next-120k} --depths ${DEPTH:-120000} --runs ${RUNS:-3} --gen 64 --tests gen GGML_VK_TIMELINE=logs/$n.tl "${e[@]}" -- "$@"
echo "$n: $(grep ' gen ' logs/$n.log | grep -v '^###' | sed -E 's/.*gen +//;s/new 4 kept [0-9]+//') | $(python3 bench/timeline.py logs/$n.tl | awk 'NR>1{printf "%s %s  ",$1,$2}')"; grep -hE 'exited|FAULT' logs/$n.log | grep -v '^###'
