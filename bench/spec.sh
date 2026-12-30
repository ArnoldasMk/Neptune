#!/bin/bash
# usage: bench/spec.sh <tag> <tree> [K=V ...] -- [server args]     bench/spec.py with the common 128K command. MIB=, SHARE=, UB=, REF= as in drun.sh
cd "$(dirname "$0")/.." || exit 1
tag=$1 tree=$2; shift 2; e=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do e+=("$1"); shift; done; shift
M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf; rm -f logs/spec-$tag.log
bench/gpurun.sh 900 spec-$tag python3 bench/spec.py $tag ${N:-192} -- LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=2 GGML_ALLOC_KEEP_CHUNKS=${KEEP:-1} "${e[@]}" \
  numactl --cpunodebind=0,2 --interleave=0,2 $tree/build/bin/llama-server -m $M -ngl 99 -cmoe -fa on -c ${CTX:-131072} -ctk q8_0 -ctv q8_0 -np 1 --jinja -t ${T:-12} --numa numactl -lm none \
  -ub ${UB:-1024} --moe-cache-mib ${MIB:-900} --moe-cache-cpu-share ${SHARE:-0.95} "$@"; echo "== $tag"; grep -v '^###' logs/spec-$tag.log
