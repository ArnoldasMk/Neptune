#!/bin/bash
# usage: bench/drun.sh <tag> <tree> [deep.py options] [K=V ...] -- [extra server args]    128K run with the common server command.
# CTX= context, UB= micro-batch, MIB= expert cache, KV= cache type, SHARE= CPU share, T= threads, STOCK=1 leaves out our environment
cd "$(dirname "$0")/.." || exit 1
tag=$1 tree=$2; shift 2; o=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do [[ "$1" == [A-Z]*=* ]] && o+=(--env "$1") || o+=("$1"); shift; done; shift
M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
[ -z "$STOCK" ] && o+=(--env LLAMA_MOE_CACHE_FUSED=1 --env LLAMA_MOE_CACHE_NODE_SPLIT=${SPLIT:-0.42} --env GGML_VK_HOST_CALL_EVENTS=${EV:-2} --env GGML_ALLOC_KEEP_CHUNKS=${KEEP:-1})
exec bench/gpurun.sh ${TMO:-5400} "$tag" python3 bench/deep.py --tag "$tag" "${o[@]}" -- \
  ${PRE-numactl --cpunodebind=0,2 --interleave=0,2} $tree/build/bin/llama-server -m $M -ngl 99 -cmoe -fa on -c ${CTX:-131072} -ctk ${KV:-q8_0} -ctv ${KV:-q8_0} \
  -np 1 --jinja -t ${T:-12} --numa numactl -lm none -ub ${UB:-1024} --moe-cache-mib ${MIB:-1100} --moe-cache-cpu-share ${SHARE:-0.75} "$@"
