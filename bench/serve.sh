#!/bin/bash
# Best measured configuration for Mistral 5 Nano on this PC, 128K context, one slot. usage: bench/serve.sh [extra llama-server arguments]
# Needs about 100 GB of free RAM and almost all VRAM of the Vega (stop polystrata-qwen4.service first). Starts in about 40 s.
# Conversations are kept in ~/.cache/neptune: after a restart they continue without reading everything again.
# NEPTUNE_TREE=wt/... runs another build.
cd "$(dirname "$0")/.." || exit 1
T=${NEPTUNE_TREE:-wt/c128}; C=${NEPTUNE_CACHE:-$HOME/.cache/neptune}; mkdir -p "$C/prompts" "$C/slots"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json   # the Vega only, not the GTX 960
export LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=2 GGML_ALLOC_KEEP_CHUNKS=1
exec numactl --cpunodebind=0,2 --interleave=0,2 $T/build/bin/llama-server \
  -m models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  -ngl 99 -cmoe -fa on -c 131072 -ctk q8_0 -ctv q8_0 -np 1 --jinja -t 12 --numa numactl \
  -lm none -ub 1024 --moe-cache-mib 1000 --moe-cache-cpu-share 0.95 \
  --ctx-checkpoints 32 --checkpoint-min-step 4096 --cache-ram 16384 --cache-disk "$C/prompts" --cache-disk-max-size 40960 --slot-save-path "$C/slots/" \
  --host 127.0.0.1 --port 8080 "$@"
