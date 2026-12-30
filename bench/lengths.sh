#!/bin/bash
# usage: bench/lengths.sh <name> <tree> [K=V ...] [-- server args]
cd "$(dirname "$0")/.." || exit 1
n=$1 t=$2; shift 2; e=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do e+=("$1"); shift; done; shift
M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf; rm -f logs/len-$n.log
bench/gpurun.sh 900 len-$n python3 bench/lengths.py -- LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=2 GGML_ALLOC_KEEP_CHUNKS=1 \
  "${e[@]}" numactl --cpunodebind=0,2 --interleave=0,2 $t/build/bin/llama-server -m $M -ngl 99 -cmoe -fa on -c 131072 \
  -ctk q8_0 -ctv q8_0 -np 1 --jinja -t 12 --numa numactl -lm none -ub ${UB:-1024} --moe-cache-mib ${MIB:-1634} --moe-cache-cpu-share 0.85 "$@"
grep -vE '^###|^Traceback|^  ' logs/len-$n.log | tail -4; grep -anE 'GGML_ASSERT' logs/server-lengths.log | cut -c1-200
