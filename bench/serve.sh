#!/bin/bash
# Best measured configuration for Mistral 5 Nano on this PC, 128K context, one slot. usage: bench/serve.sh [--ngram | --no-drafts] [extra llama-server arguments]
# Default: MTP, the draft head of the model guesses one token and the model checks it together with the next one.
# --ngram: n-gram drafts in place of MTP. They make repeated code faster (28 -> 41 tok/s at 120K), other text can get slower (29 -> 27). About 400 MiB less VRAM. --no-drafts: none of both.
# MTP and the other two modes cannot use the saved conversations of each other, they read them again once.
# Needs about 100 GB of free RAM and almost all VRAM of the Vega (stop polystrata-qwen4.service first). Starts in about 40 s.
# Conversations are kept in ~/.cache/neptune: after a restart they continue without reading everything again.
# It runs the frozen copy wt/bin-serve (made by bench/freeze.sh . serve). NEPTUNE_TREE=. runs the build of the main folder instead.
cd "$(dirname "$0")/.." || exit 1
T=${NEPTUNE_TREE:-wt/bin-serve}; C=${NEPTUNE_CACHE:-$HOME/.cache/neptune}; mkdir -p "$C/prompts" "$C/slots"
# MTP: its context shares the compute buffer, so no experts are kept there (BORROW=0)
drafts=(-md models-local/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 1 -cmoed -ngld 99 -ctkd q8_0 -ctvd q8_0)
export LLAMA_MOE_CACHE_BORROW=0 LLAMA_MTP_SHARE_EMBD=1 LLAMA_SPEC_DRAFT_MOE_CACHE_MIB=140; KEEP=2
args=(); for a in "$@"; do case "$a" in
  # drafts of 7 tokens when the last 20 were written before
  --ngram) drafts=(--spec-type ngram-simple --spec-ngram-simple-size-n 20 --spec-ngram-simple-size-m 7);;&
  --no-drafts|--no-ngram) drafts=();;&
  # generation: experts also in the part of the compute buffer that only prompts use
  --ngram|--no-drafts|--no-ngram) export LLAMA_MOE_CACHE_BORROW=8,900; KEEP=1;;
  *) args+=("$a");; esac; done
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json   # the Vega only, not the GTX 960
# generation: experts on the CPU split over both memory nodes (SPLIT= share of node 0, 0.40 because it has one RAM module less), the GPU waits for them itself
export LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=${SPLIT:-0.40} GGML_VK_HOST_CALL_EVENTS=2
# prompts: experts streamed on a second queue, attention in chunks, a compute buffer that is not allocated again
export LLAMA_MOE_CACHE_STREAM=256 LLAMA_NEMOCHONK_ATTN_CHUNK=512,128
# all large buffers get their full size at the start: a block of 800 MiB that is allocated again in a long chat can land in system memory, and a job
# on the device that reads it takes more than the 2 s after which the driver resets the queue. 128 MiB: 1 KiB for each token of -c
export GGML_ALLOC_KEEP_CHUNKS=$KEEP GGML_VK_SCRATCH_MIB=128
# prompts of 9 to 1800 tokens: route first, then copy only the experts that many tokens use, the CPU computes the others
export LLAMA_MOE_CACHE_ROUTE=9,1800
# context checkpoints also within long messages. The same as -b: they are made only at the end of a batch, and a batch that is cut makes small chunks, which are slow
export LLAMA_CHECKPOINT_EVERY=6144
exec numactl --cpunodebind=0,2 --interleave=0,2 $T/build/bin/llama-server \
  -m models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  -ngl 99 -cmoe -fa on -c 131072 -ctk q8_0 -ctv q8_0 -np 1 --jinja -t 16 --numa numactl \
  -lm none -b 6144 -ub 3072 --moe-cache-mib 1634 --moe-cache-cpu-share 0.99 \
  --ctx-checkpoints 40 --checkpoint-min-step 4096 --cache-ram 16384 --cache-disk "$C/prompts" --cache-disk-max-size 40960 --slot-save-path "$C/slots/" \
  "${drafts[@]}" \
  --host 127.0.0.1 --port 8080 "${args[@]}"
