# Report, 30 December 2026: 128K context

Measured with 120,000 tokens in a context of 131,072, one slot, q8_0 KV cache, 224 GB of RAM (channel A one module short), unless marked
"estimate". Merged into `neptune` and tagged `neptune-128k-v1`, nothing is pushed. Section 6 has the commands to repeat everything. The report of
the first night is `MORNING-2026-12-29.md`.

## 1. Result

| | Stock, command of the brief | Stock, best settings | Neptune | From settings | From code |
|---|---|---|---|---|---|
| Prompt | 28 tok/s | 112 tok/s | **253 tok/s** | 4.0x | 2.3x |
| Generation | 5.7 to 9.6 tok/s | 9.4 tok/s | **about 28 tok/s** (26 to 29 depending on the text, 20 in the first answer after a start) | about none | 3.0x |

- Five alternating runs of the last two, two runs of the first. The first answer is slower because the expert cache is still cold.
- **An earlier version of this report said 28.6 tok/s. That was one text**, the one of the comparison with stock, and it
  gave 28.0 in the afternoon. All warm runs of the day are between 26.2 and 29.0.
- **The target of 30 tok/s is missed by about 7% on normal text.** N-gram drafts lift a repeated code edit at 120K from 27.7 to 41.2 tok/s (31.5 the
  first time), but text with wrong guesses drops from 28.9 to 26.7. `serve.sh` has them on.
- From one empty context up, with 4K, 32K, 64K and 120K tokens: generation 26.2, 26.6, 26.7 and 26.3 tok/s, prompts 281, 276, 265 and 250.
- The merge did not change the speed: 4 alternating rounds with 4 texts, the same within 0.1 tok/s.
- All runs with their full commands are in `bench/results-deep.csv`. Rows of `sk-ours` from before 16:00 name the commit of the main folder, the
  engine was 9416e376b, which is the same code as the merge.

## 2. Where the time goes (34.4 ms per token)

| GPU | of which waiting for the CPU | Between tokens | Preparing | Waiting outside the GPU | CPU experts, mostly hidden behind the GPU |
|---|---|---|---|---|---|
| 31.4 ms | 1.4 ms | 1.5 ms | 0.7 ms | 0.8 ms | 15.4 ms |

Pure GPU work went from 28.9 to about 25 ms when measured per operation. Below 25 ms is not reached: reading the weights alone takes
13.4 ms, the rest is spread over many small steps with a wait between them.

VRAM: weights 4379 MiB, KV cache 680, state 54, compute 976, expert cache 1600 (501 experts).
With `-c 32768` the KV cache takes 170 MiB instead of 680, everything else is the same.

## 3. Your points

- **Reuse:** a follow-up reads only its new tokens (7 to 61 tokens, 2 to 4 s in total). After a restart too (8 tokens). An edit in the
  middle of a long message goes back to the last checkpoint before it, so it reads at most 8192 tokens more than needed.
- **Quality at 128K:** 12 of 12 facts found at depths of 2 to 98%, in both directions.
  Against f16, Neptune (KL 0.0011) is as close as stock (0.0014). Stock also finds 12 of 12. Neptune against stock: same best token 64 of 64.
- **Text can differ from run to run.** Greedy answers can change after some tokens when the cache or drafts put an expert on the CPU instead
  of the GPU, because both round differently.
- **Slow first long prompt:** the compute buffer was freed and allocated again, sometimes in system memory. Fixed.
- **MTP:** works, no checkpoint restores, but slower (measured in a short context): 1 draft token 22 to 26 tok/s, 2 tokens 22 to 30, no draft 29 to 30.
- **BF16 tensors:** there are none, the other weights are Q8_0 and F32. Nothing to convert.
- **PolyStrata**: the first test (70 tok/s prompts) was wrong. Its build had the GPU switched off for the experts of a prompt. With the int8 kernel
  that the user wrote for the Vega it reads about 160 tok/s and writes about 22 at 120K. That beats stock llama.cpp (112 and 9.4), but not
  Neptune (250 and 28). Section 7.
- **Refilling the expert cache after a prompt:** no gain (28.5 with and without), not kept.

## 4. Incidents

- No GPU fault. The comparison runs reached 82 C at most, without a pause. Longer runs reached 88 C at the junction sensor: the script then paused them until 70 C,
  as the brief asks, and marked the results.
- **Your 2 TB SSD is failing** (`/dev/sda`, Samsung 870 EVO, `/mnt/SamsungSSD`, 1.6 TB used): thousands of read errors today, always in the same few
  places. Neptune is not on it. Back it up.

## 5. Decisions (30 December)

1. `phase5-128k` is merged into `neptune`. Before the tag: cache tests 23 of 23, CPU kernel 294 of 294, fused Nano steps 9 of 9, and 13,949 of
   13,949 checks of the operations that the changes touch.
2. No more optimising, the speed is accepted as it is.
3. N-gram drafts stay on. `bench/serve.sh --no-ngram` turns them off.
4. `/mnt/SamsungSSD` is not read, written or tested any more. No command below uses it.

## 6. Run everything again after the RAM is fixed

All commands run in `~/projektai/Neptune`. The value behind `->` is the one measured on 30 December with 224 GB.

**First, after every reboot:** `polystrata-qwen4.service` is enabled, so it starts by itself. It takes the whole Vega and reads its model from
the failing SSD.

```sh
cd ~/projektai/Neptune
systemctl --user stop polystrata-qwen4      # "disable --now" instead of "stop" keeps it off after reboots too
git switch neptune                          # or: git switch --detach neptune-128k-v1
```

**Build** (about 2 minutes each)

```sh
bench/build.sh .                            # Neptune, into build/
bench/freeze.sh . serve                     # the copy that serve.sh and the benchmarks use: wt/bin-serve
[ -d wt/stock ] || git worktree add --detach wt/stock b13638
bench/build.sh wt/stock                     # llama.cpp without changes, for the comparison
```

**Tests** (1 minute)

```sh
ninja -C build test-neptune-mxfp4 test-nemochonk-ops
build/bin/test-neptune-mxfp4 | tail -1                                                      # -> 0 of 294 failed
bench/gpurun.sh 300 t-nemo build/bin/test-nemochonk-ops; tail -2 logs/t-nemo.log            # -> 0 of 9 failed
bench/gpurun.sh 600 t-moe build/bin/test-moe-cache-ops; tail -2 logs/t-moe.log              # -> 23 passed, 0 failed
```

**Is the RAM fixed?** Run this with nothing else running.

```sh
mkdir -p bench/raw; free -g | grep Mem                                                      # -> 220, with 8 modules about 251
gcc -O2 -march=native -pthread bench/numa_bw.c -o bench/raw/numa_bw -lnuma
gcc -O2 -march=native -fopenmp bench/numa_map.c -o bench/raw/numa_map -lnuma
gcc -O2 -march=znver1 -pthread bench/memtest.c -o bench/raw/memtest -lnuma
bench/raw/numa_bw bw 0-15 0,2                                                               # -> 39.9 GB/s
for n in "0 40 0" "2 40 8"; do bench/raw/numa_map $n | awk '{s+=$2} END{printf "%.1f GB/s\n", s/NR}'; done   # -> node 0: 22.5, node 2: 32.6. Fixed: about the same
bench/raw/memtest 0 20 1 8 | tail -1; bench/raw/memtest 2 20 1 8 | tail -1                  # -> 0 errors. More GiB (2nd number) and rounds (3rd) test more
```

**Start** (ready in about 30 s, then http://127.0.0.1:8080)

```sh
bench/serve.sh                              # n-gram drafts on
bench/serve.sh --no-ngram                   # n-gram drafts off
```

**Benchmarks.** Stop the server first, they need the whole Vega.

```sh
bench/stock.sh                              # stock, best settings, against Neptune, 5 rounds, 15 minutes   -> 9.4 and 112, 28 and 250 tok/s
bench/stock.sh brief                        # stock, command of the brief, 5 minutes                        -> 5.7 to 9.6 and 28 tok/s

# all depths from an empty context, 15 minutes
UB=2048 MIB=1634 SHARE=0.85 bench/drun.sh depths wt/bin-serve --depths 4096,32768,65536,120000 --runs 3 --save depths-120k \
  LLAMA_MOE_CACHE_STREAM=256 LLAMA_NEMOCHONK_ATTN_CHUNK=512; grep -E '^ +[0-9]+ (gen|prompt)' logs/depths.log | cut -c1-70
                                            # -> generation 26 to 27, prompts 281, 276, 265 and 250 tok/s

# quality with a full context, 9 minutes: facts, then the probabilities against the f16 reference
UB=2048 bench/needle.sh final wt/bin-serve                                                  # -> facts 12/12, reverse 12/12
python3 bench/needle.py compare f16 final                                                   # -> KL 0.0011

bench/gpurun.sh 600 ngram bench/ngram.py; cat logs/ngram.log                                # n-gram drafts on and off, 3 minutes
bench/gpurun.sh 1800 reuse python3 bench/reuse.py; cat logs/reuse.log                       # context reuse, 5 minutes
```

The 120K runs load the saved context `models-local/slots/next-120k`. If it is gone, run the depths command with `--save next-120k`.
Results are added to `bench/results-deep.csv`. The column `ram` follows the memory that Linux sees, so old and new runs stay apart.

**One setting depends on the missing module.** The CPU experts are split 42 to 58 between the memory nodes because node 0 has the slot that is empty.
With all modules an even split is probably better (estimate). To check:

```sh
for s in 0.42 0.46 0.50; do SPLIT=$s UB=2048 MIB=1634 SHARE=0.85 bench/drun.sh split-$s wt/bin-serve --load next-120k --depths 120000 --runs 3 --tests gen \
  LLAMA_MOE_CACHE_STREAM=256 LLAMA_NEMOCHONK_ATTN_CHUNK=512 > /dev/null; grep -E '^ +[0-9]+ gen' logs/split-$s.log | cut -c1-70; done   # -> 28.0 with 0.50
SPLIT=0.50 bench/serve.sh                   # try a value; to keep it change 0.42 in bench/serve.sh
```

## 7. PolyStrata with the changes for the Vega (30 December, evening)

| 120K tokens in context | Prompt | Generation |
|---|---|---|
| Stock llama.cpp, best settings | 112 | 9.4 |
| PolyStrata, first test (wrong build) | 70 | 21.8 |
| PolyStrata with the user's kernels, stage 512 MB | 156 | 21.8 |
| PolyStrata with the user's kernels, stage 1024 MB | 162 | 19.8 |
| Neptune | 250 | 28 |

- Newest PolyStrata (3a85be5f4) with 7 of the user's commits for gfx900. The one for several tokens at once (0c078c66d) is left out, it matters for MTP only.
- Three things kept his int8 kernel off: my stubs, a default that takes the Vega build for an old NVIDIA card (`gemm_iq_i8_turing`), and a missing
  function (`hip_i8_k128_grouped`), which crashed the engine.
- The engine reaches 85 C more often than Neptune: 259 s of pauses while it read 120,000 tokens. Pauses are left out of the numbers.
- PolyStrata was not tuned for NemoChonk on this PC. MTP was not tested with it.
- Built with the ROCm of the system, not with the one on `/mnt/SamsungSSD`. Patch, scripts and logs: `bench/runs/2026-12-30/polystrata`.
