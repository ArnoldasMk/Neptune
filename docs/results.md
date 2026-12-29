# Benchmark results

Every timed run, failed experiments included. Written by `bench/report.py` from `bench/results.csv`, which also has the full
commands. All values are tokens per second, measured on the target PC (224 GB, channel A one module short).

- `gen`: 256 generated tokens, three different prompts. `4k`: a 4,096-token prompt.
- Common command: `numactl --cpunodebind=0,2 --interleave=0,2 llama-server -ngl 99 -cmoe -fa on -c 32768 -ctk q8_0
  -ctv q8_0 -np 1 --jinja -t 16 --numa numactl -ub 256`
- "Other cores": the most CPU cores used by other programs during one of the runs. The PC was not idle all night, so compare
  runs with similar values.

Known problems with some rows:

- `p4-mmap-off`: the model was partly read from disk, because an earlier memory test had pushed it out of RAM. Not valid as a
  baseline for `p4-mmap-on`.

<!-- table start -->
| Tag | Test | Median | Range | Runs | Other cores | Commit | Options that differ from the common command |
|---|---|---|---|---|---|---|---|
| base-first | gen | 10.18 | 10.12 to 10.33 | 3 | 11.3 | 01353884d | none |
| base-4k | 4k | 22.73 | 20.62 to 22.95 | 3 | 10.5 | 95d2b8c31 | none |
| thr-02-8 | gen | 8.83 | 8.82 to 8.87 | 3 | 1.6 | 432e28f36 | `-t 8` |
| thr-02-24 | gen | 11.21 | 11.08 to 11.48 | 3 | 0.9 | 432e28f36 | `-t 24` |
| thr-02-32 | gen | 11.15 | 10.59 to 11.36 | 3 | 0.8 | 432e28f36 | `-t 32` |
| thr-02-16 | gen | 10.40 | 10.34 to 10.51 | 3 | 1.1 | 432e28f36 | none |
| cache-main-mmap-s0 | gen | 3.13 | 2.90 to 3.27 | 3 | 1.8 | 432e28f36 | `--moe-cache-mib 1536 --moe-cache-cpu-share 0` |
| cache-main-mmap-s0.5 | gen | 4.56 | 4.30 to 4.67 | 3 | 1.2 | 432e28f36 | `--moe-cache-mib 1536 --moe-cache-cpu-share 0.5` |
| cache-main-mmap-s0.95 | gen | 7.25 | 7.03 to 7.42 | 3 | 1.2 | 432e28f36 | `--moe-cache-mib 1536 --moe-cache-cpu-share 0.95` |
| cache-main-none-s0 | gen | 12.29 | 11.05 to 12.31 | 3 | 1.8 | 432e28f36 | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0` |
| cache-main-none-s0.5 | gen | 8.99 | 8.97 to 9.52 | 3 | 1.0 | 432e28f36 | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0.5` |
| cache-main-none-s0.95 | gen | 7.60 | 7.26 to 8.46 | 3 | 1.1 | 432e28f36 | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0.95` |
| cache-p2-none-s0 | gen | 15.26 | 14.21 to 15.62 | 3 | 1.8 | 0ba7dd6ad | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0` |
| cache-p2s-none-s0.5 | gen | 13.55 | 12.54 to 13.63 | 3 | 0.7 | 88ec4398a | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0.5` |
| cache-p2s-none-s0.8 | gen | 10.32 | 10.08 to 10.36 | 3 | 1.0 | 88ec4398a | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0.8` |
| cache-p2s-none-s0.95 | gen | 9.13 | 8.81 to 9.80 | 3 | 1.1 | 88ec4398a | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0.95` |
| cache-p2s-none-s1 | gen | 9.66 | 9.54 to 9.77 | 3 | 1.1 | 88ec4398a | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 1` |
| p4-mmap-off | gen | 8.83 | 8.51 to 9.56 | 3 | 3.5 | f5e347f46 | `GGML_NEPTUNE_MXFP4=0` |
| p4-mmap-on | gen | 10.56 | 10.49 to 10.71 | 3 | 3.4 | f5e347f46 | none |
| p4-mmap-on-t24 | gen | 10.80 | 10.76 to 11.32 | 3 | 3.9 | f5e347f46 | `-t 24` |
| next-1536-s0 | gen | 15.02 | 13.95 to 15.42 | 3 | 4.2 | 9dacc1a75 | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0` |
| next-1536-s0.25 | gen | 14.36 | 13.50 to 14.58 | 3 | 0.8 | 376295cd9 | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0.25` |
| next-1536-s0.5 | gen | 14.84 | 14.64 to 15.23 | 3 | 0.7 | 376295cd9 | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0.5` |
| next-1536-s0.75 | gen | 12.17 | 11.88 to 12.53 | 3 | 0.8 | 376295cd9 | `-lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0.75` |
| next-1024-s0 | gen | 13.78 | 13.05 to 14.29 | 3 | 1.8 | 376295cd9 | `-lm none --moe-cache-mib 1024` |
| next-2048-s0 | gen | 15.81 | 14.99 to 16.12 | 3 | 1.8 | 376295cd9 | `-lm none --moe-cache-mib 2048` |
| next-2400-s0 | gen | 16.56 | 15.52 to 16.83 | 3 | 1.7 | 376295cd9 | `-lm none --moe-cache-mib 2400` |
| next-1536-s0-4k | 4k | 74.69 | 74.64 to 74.94 | 3 | 1.7 | 376295cd9 | `-lm none --moe-cache-mib 1536` |
| copy-1536-s0.5 | gen | 15.74 | 15.03 to 16.06 | 3 | 0.6 | 376295cd9 | `LLAMA_MOE_CACHE_CPU_COPY=1 -lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0.5 -lv 4` |
| copy-1536-s0.75 | gen | 15.39 | 14.26 to 15.75 | 3 | 2.7 | 376295cd9 | `LLAMA_MOE_CACHE_CPU_COPY=1 -lm none --moe-cache-mib 1536 --moe-cache-cpu-share 0.75 -lv 4` |
| q-2300-s0.6-copy | gen | 16.56 | 16.35 to 16.90 | 3 | 6.3 | 376295cd9 | `LLAMA_MOE_CACHE_CPU_COPY=1 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.6` |
| q-2300-s0.6-copy-bs | gen | 17.08 | 15.92 to 17.43 | 3 | 7.7 | 376295cd9 | `LLAMA_MOE_CACHE_CPU_COPY=1 -lm none --moe-cache-mib 2200 --moe-cache-cpu-share 0.6` |
| ub512 | 4k | 113.73 | 113.16 to 113.83 | 3 | 8.7 | 376295cd9-dirty | `-ub 512 -lm none --moe-cache-mib 1024` |
| ub1024 | 4k | 168.10 | 137.09 to 168.91 | 3 | 8.9 | 376295cd9-dirty | `-ub 1024 -lm none --moe-cache-mib 1024` |
| ub1024-12k | 12k | 169.07 | 136.47 to 169.76 | 3 | 8.7 | 376295cd9-dirty | `-ub 1024 -lm none --moe-cache-mib 1024` |
| fu-2300-s0.6 | gen | 18.60 | 18.55 to 19.17 | 3 | 7.7 | 88da3a841 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.6` |
| fu-2300-s0.75 | gen | 19.60 | 18.64 to 19.90 | 3 | 5.5 | 88da3a841 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.75` |
| fu-2300-s0.9 | gen | 19.23 | 18.88 to 19.88 | 3 | 1.5 | 88da3a841 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.9` |
| fu-2300-s0.75-t12 | gen | 19.62 | 19.58 to 19.79 | 3 | 7.7 | 88da3a841 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.75` |
| fu-2300-s0.75-t14 | gen | 19.10 | 18.90 to 19.41 | 3 | 8.7 | 88da3a841 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 14 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.75` |
| fu-2300-s0.75-t20 | gen | 16.75 | 16.33 to 16.78 | 3 | 7.9 | 88da3a841 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 20 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.75` |
| skip-off-1 | gen | 19.35 | 18.97 to 19.61 | 3 | 5.3 | 5f29beab2 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_DISABLE_SLOT_SKIP=1 -t 12 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.75` |
| skip-on-1 | gen | 19.26 | 18.51 to 20.00 | 3 | 7.9 | 5f29beab2 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.75` |
| skip-off-2 | gen | 19.56 | 19.20 to 19.94 | 3 | 8.0 | 5f29beab2 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_DISABLE_SLOT_SKIP=1 -t 12 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.75` |
| skip-on-2 | gen | 18.58 | 18.02 to 19.13 | 3 | 7.9 | 5f29beab2 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -lm none --moe-cache-mib 2300 --moe-cache-cpu-share 0.75` |
| bal-s0.75-off | gen | 19.28 | 19.09 to 20.18 | 3 | 7.9 | 5f29beab2 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_DISABLE_SLOT_SKIP=1 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| bal-s0.6-on | gen | 17.63 | 17.44 to 17.97 | 3 | 8.0 | 5f29beab2 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.6` |
| bal-s0.6-off | gen | 17.33 | 16.94 to 17.80 | 3 | 3.5 | 5f29beab2 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_DISABLE_SLOT_SKIP=1 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.6` |
| confirm-base-1 | gen | 10.83 | 10.72 to 10.90 | 3 | 1.2 | 3d59933a6 | none |
| confirm-base-1-4k | 4k | 24.60 | 24.60 to 24.60 | 1 | 1.8 | ed7d90e4a | none |
| confirm-best-1 | gen | 18.83 | 18.29 to 19.42 | 3 | 1.2 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| confirm-best-1 | 4k | 166.91 | 109.23 to 168.07 | 3 | 1.8 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| confirm-base-2 | gen | 10.43 | 10.09 to 10.46 | 3 | 1.4 | ed7d90e4a | none |
| confirm-base-2-4k | 4k | 22.11 | 22.11 to 22.11 | 1 | 1.7 | ed7d90e4a | none |
| confirm-best-2 | gen | 18.17 | 18.05 to 18.77 | 3 | 0.9 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| confirm-best-2 | 4k | 167.07 | 109.04 to 168.30 | 3 | 1.7 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| confirm-base-3 | gen | 9.81 | 9.80 to 9.85 | 3 | 1.3 | ed7d90e4a | none |
| confirm-base-3-4k | 4k | 22.32 | 22.32 to 22.32 | 1 | 1.7 | ed7d90e4a | none |
| confirm-best-3 | gen | 18.23 | 18.03 to 18.32 | 3 | 1.0 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| confirm-best-3 | 4k | 166.88 | 108.79 to 167.80 | 3 | 1.7 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| confirm-base-4 | gen | 9.85 | 9.59 to 9.87 | 3 | 1.3 | ed7d90e4a | none |
| confirm-base-4-4k | 4k | 21.02 | 21.02 to 21.02 | 1 | 1.7 | ed7d90e4a | none |
| confirm-best-4 | gen | 18.71 | 18.08 to 19.30 | 3 | 1.0 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| confirm-best-4 | 4k | 166.83 | 106.04 to 168.02 | 3 | 1.7 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| confirm-base-5 | gen | 9.22 | 8.22 to 9.73 | 3 | 4.0 | ed7d90e4a | none |
| confirm-base-5-4k | 4k | 20.51 | 20.51 to 20.51 | 1 | 4.4 | ed7d90e4a | none |
| confirm-best-5 | gen | 17.81 | 17.78 to 18.94 | 3 | 5.0 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| confirm-best-5 | 4k | 168.54 | 106.00 to 169.41 | 3 | 8.8 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| ev0-1 | gen | 19.35 | 19.22 to 19.93 | 3 | 8.0 | c4fa5b64f-dirty | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=0 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| ev1-1 | gen | 20.16 | 19.90 to 20.52 | 3 | 7.8 | c4fa5b64f-dirty | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=1 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| ev0-2 | gen | 19.28 | 18.67 to 19.33 | 3 | 8.0 | c4fa5b64f-dirty | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=0 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| ev1-2 | gen | 19.66 | 19.09 to 19.83 | 3 | 7.9 | c4fa5b64f-dirty | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=1 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| ub2048 | 4k | 187.15 | 185.63 to 187.96 | 3 | 8.8 | c4fa5b64f-dirty | `GGML_VK_MAX_SUBMIT_GFLOP=100 LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -c 16384 -t 12 -ub 2048 -lm none --moe-cache-mib 900 --moe-cache-cpu-share 0.75 -b 2048` |
| ub2048 | gen | 17.82 | 17.76 to 17.89 | 3 | 8.0 | c4fa5b64f-dirty | `GGML_VK_MAX_SUBMIT_GFLOP=100 LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -c 16384 -t 12 -ub 2048 -lm none --moe-cache-mib 900 --moe-cache-cpu-share 0.75 -b 2048` |
| tv-next-1 | 4k | 168.66 | 109.76 to 169.69 | 3 | 7.1 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| tv-tv-1 | 4k | 170.88 | 109.94 to 171.37 | 3 | 5.2 | 4d11bfbb2 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| tv-next-2 | 4k | 168.46 | 108.53 to 169.17 | 3 | 8.7 | c4fa5b64f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| tv-tv-2 | 4k | 170.71 | 109.85 to 171.66 | 3 | 8.8 | 4d11bfbb2 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| ub4096-tv | 4k | 137.92 | 136.17 to 138.51 | 3 | 8.8 | 4d11bfbb2 | `GGML_VK_MAX_SUBMIT_GFLOP=100 LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -c 16384 -t 12 -ub 4096 -lm none --moe-cache-mib 600 --moe-cache-cpu-share 0.75 -b 4096` |
| ub4096-tv | 12k | 183.15 | 182.18 to 183.33 | 3 | 8.8 | 4d11bfbb2 | `GGML_VK_MAX_SUBMIT_GFLOP=100 LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -c 16384 -t 12 -ub 4096 -lm none --moe-cache-mib 600 --moe-cache-cpu-share 0.75 -b 4096` |
| ev0-3 | gen | 18.95 | 18.82 to 19.25 | 3 | 8.2 | 577c90b3f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=0 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| ev1-3 | gen | 19.54 | 19.46 to 19.56 | 3 | 8.2 | 577c90b3f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=1 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| ev0-4 | gen | 19.18 | 18.68 to 19.39 | 3 | 8.1 | 577c90b3f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=0 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| ev1-4 | gen | 19.91 | 19.51 to 20.43 | 3 | 4.5 | 577c90b3f | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=1 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| final | gen | 19.70 | 19.52 to 20.29 | 3 | 7.4 | f1401c0b9 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=1 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
| final | 4k | 167.51 | 106.80 to 168.96 | 3 | 4.8 | f1401c0b9 | `LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=1 -t 12 -ub 1024 -lm none --moe-cache-mib 1800 --moe-cache-cpu-share 0.75` |
<!-- table end -->
