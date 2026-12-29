#!/bin/bash
# Best measured configuration for Mistral 5 Nano on this PC. usage: bench/serve.sh [extra llama-server arguments]
# Needs about 95 GB of free RAM, almost all VRAM of the Vega (stop polystrata-qwen4.service first), and 45 s to start.
cd "$(dirname "$0")/.." || exit 1
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json   # the Vega only, not the GTX 960
export LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=1
exec numactl --cpunodebind=0,2 --interleave=0,2 wt/next/build/bin/llama-server \
  -m models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  -ngl 99 -cmoe -fa on -c 32768 -ctk q8_0 -ctv q8_0 -np 1 --jinja -t 12 --numa numactl \
  -lm none -ub 1024 --moe-cache-mib 1800 --moe-cache-cpu-share 0.75 --host 127.0.0.1 --port 8080 "$@"
