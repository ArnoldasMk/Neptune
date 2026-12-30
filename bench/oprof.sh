#!/bin/bash
# usage: bench/oprof.sh <tag> <tree> <slot> <depth> [K=V ...]    GPU time per token by operation at a saved depth (GGML_VK_PERF_LOGGER)
cd "$(dirname "$0")/.." || exit 1
tag=$1 tree=$2 slot=$3 depth=$4; shift 4; rm -f logs/$tag.log
SHARE=${SHARE:-0.98} TMO=600 bench/drun.sh $tag $tree --load $slot --depths $depth --runs 1 --gen 48 --tests gen GGML_VK_PERF_LOGGER=1 "$@" --
grep -E 'exited|FAULT' logs/$tag.log | grep -v '^###'; python3 bench/vkprof.py logs/server-$tag.log 70 > logs/$tag.ops; head -${N:-14} logs/$tag.ops
