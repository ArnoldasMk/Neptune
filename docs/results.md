# Benchmark results

Every timed run, failed experiments included. Written by `bench/report.py` from `bench/results.csv`, which also has the full
commands. All values are tokens per second, measured on the target PC on 2026-12-29.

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
<!-- table end -->
