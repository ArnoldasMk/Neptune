#!/bin/bash
# usage: bench/pp.sh <tag> <tree> [K=V ...] [-- server args]     prompt speed: first 6144 tokens, then 3 x 2048 more. MIB=, UB=, SHARE= as in drun.sh
cd "$(dirname "$0")/.." || exit 1
n=$1 t=$2; shift 2; e=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do e+=("$1"); shift; done; shift
rm -f logs/$n.log logs/$n.temps
TEMP_S=0.5 SHARE=${SHARE:-0.85} TMO=${TMO:-900} bench/drun.sh $n $t --depths ${DEPTH:-6144} ${LOAD:+--load $LOAD} --runs 3 --new ${NEW:-2048} --tests ${TESTS:-prompt} "${e[@]}" -- "$@"
echo "== $n"; grep -E 'fill|prompt |gen |disturbed|exited|FAULT|rror' logs/$n.log | grep -v '^###' | sed -E 's/ +sclk.*sha/ sha/;s/junction max/max/' | cut -c1-150
echo "   vram $(awk '{for(i=1;i<=NF;i++) if($i~/vram_mib/) print $i}' logs/$n.temps | uniq | cut -d= -f2 | sort -n | tail -1), hottest $(grep -oE 'junction=[0-9]+' logs/$n.temps | cut -d= -f2 | sort -n | tail -1) C, pauses $(grep -c PAUSED logs/$n.temps)"
