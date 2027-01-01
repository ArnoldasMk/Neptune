# Decisions

What was kept or dropped in the overnight run of 2026-12-29, and why. Numbers are measured, medians in tokens per second.
The commands and all runs are in `docs/results.md`.

## Kept (on the integration branch `neptune-next`, not merged into `neptune`)

| Change | Effect | Switch |
|---|---|---|
| Pinned load mode (`-lm none`), no code | 4K prompt 22.7 -> 74.7 at micro-batch 256 | `-lm` |
| Micro-batch 1024, no code | 4K prompt 74.7 -> 168 | `-ub` |
| In-graph expert cache (#34984 / #34968) | generation 12.3 -> 15.3 with the same cache of 1536 MiB | `LLAMA_MOE_CACHE_IN_GRAPH=0` |
| MXFP4 kernel for Zen+ with prefetch | CPU expert time 50 to 52 -> 40 to 41 ms per token | `GGML_NEPTUNE_MXFP4=0` |
| Experts split over the NUMA nodes, chain as one operation | CPU part of a layer 736 -> 473 us, generation 14.7 -> 18.9 (one prompt) | `LLAMA_MOE_CACHE_FUSED=1` turns it on |
| Events instead of a fence for each hand-off to the CPU | generation 19.2 -> 19.8, faster in 11 of 12 pairs | `GGML_VK_HOST_CALL_EVENTS=1` turns it on |
| Job size of a large graph after a small one (Tensor Vega 0014) | Safety, no speed claim | none |
| No replay of graphs with a host call | Correctness of #34968 on b13638 | none |

## Dropped

| Change | Why |
|---|---|
| Skipping empty expert slots on the GPU (`phase2-skip-slots`) | Not faster: 19.3 and 18.6 with it, 19.4 and 19.6 without. That work overlaps the CPU part |
| Interleaved second copy (`LLAMA_MOE_CACHE_CPU_COPY`) | Works (12.2 -> 15.4 at share 0.75), but the split by nodes is faster. Kept in the code for other expert shapes |
| 2 MiB pages for the experts | 18.5 against 18.9, and scattered reads were slower too |
| Threads on the two dies without memory | One token of experts took 89 ms on 31 cores, 42 ms on 16 |
| More than 16 threads | 20 threads: 16.8 against 19.6 |
| Memory-mapped experts with a cache | 3.1 to 7.3, slower than no cache at all |
| A fixed set of popular experts in VRAM | Simulated hit rate 2 to 5%, against 37 to 51% for the policy of llama.cpp |
| Importing interleaved memory into Vulkan | Not tried. A comment in ggml-vulkan says amdgpu faults all its pages again on each submission |

## Ready, but not merged

| Change | Effect | Why not merged |
|---|---|---|
| Tensor Vega 0003 (`phase3-tensor-vega`) | 4K prompt 168.6 -> 170.8, same text, all 5478 operation tests pass | It has no switch, which our rules ask for |
| Events in both directions (`GGML_VK_HOST_CALL_EVENTS=2`) | Not tested | If the server is killed during a token, the GPU waits until the driver resets it. Test it only with the user present |

## Choices on the way

- **Micro-batch 1024.** 2048 reads prompts 12% faster (187 against 167) but leaves only about 900 MiB for the expert cache, and
  generation drops to 17.8. 4096 is slower for both.

- **#34968 without #34984.** Both change the same shaders, and #34968 has its own complete set. Merging them by hand was riskier than
  taking one set and porting the two later fixes of #34984.
- **CPU share 0.75.** With the split experts, 0.6 gave 18.6, 0.75 gave 19.6 and 0.9 gave 19.2 at a cache of 2300 MiB.
- **12 threads.** As fast as 16 (19.6 both) and leaves cores for the desktop.
- **42% of the rows on node 0**, because it reads 24 GB/s and node 2 reads 33: 18.9 against 17.7 with an even split.
- **Quality reference.** GPU and CPU round differently, so texts differ from the baseline after some tokens. Against a run with
  32-bit GPU arithmetic, the KL divergence is 0.0068 for the baseline's CPU experts, 0.0065 for stock GPU experts and 0.0067 for
  `neptune-next`, all +/- 0.0002. None is worse than the others.

# Second run: 128K context (30 December 2026)

All numbers: context 131072, one slot, KV q8_0, 224 GB of RAM with channel A one module short. Branch `phase5-128k`.

## Kept

| Change | Effect | Switch |
|---|---|---|
| The CPU computes experts while the GPU runs the mixer and the shared expert | device idle for the CPU 12.3 -> 1.6 ms per token | `LLAMA_NEMOCHONK_EARLY_ROUTE=0` |
| Skip empty expert slots (dropped yesterday, the gain was hidden by waiting) | expert products 7.2 -> 2.3 ms | `GGML_VK_DISABLE_SLOT_SKIP=1` |
| Attention reads only the 2048 selected rows, for one token | 4.2 -> 1.5 ms at 120K | `LLAMA_TOP_K_ROWS=0` |
| New kernels for scoring and selection | 274 -> 73 us and 268 -> 110 us per layer | `GGML_VK_DISABLE_INDEXER_FEW`, `LLAMA_TOP_K_SORT` |
| The GPU waits for the CPU itself, at most 1 second | about 2 ms | `GGML_VK_HOST_CALL_EVENTS=1` or `0` |
| Small inputs inside the command buffer instead of 14 uploads per token | about 2 ms | `GGML_VK_INLINE_INPUTS=0` |
| GDP layer and residual streams as single operations | pure GPU time 28.9 -> 25.1 ms | `LLAMA_NEMOCHONK_FUSED=0` |
| Compute buffer keeps its blocks, waits for freed VRAM | first prompt 118 -> 160 tok/s | `GGML_ALLOC_KEEP_CHUNKS`, `GGML_VK_DISABLE_WAIT_FOR_ROOM` |
| Experts of a prompt stream on a second queue | 163 -> 221 tok/s | `LLAMA_MOE_CACHE_STREAM` |
| Attention of a prompt in chunks, selected rows only, mask made on the GPU | 143 -> 205 tok/s at 120K, micro-batch 2048 possible | `LLAMA_NEMOCHONK_ATTN_CHUNK` |
| Checkpoints within long messages, and thinning instead of dropping the oldest | an edit does not read everything again | `LLAMA_CHECKPOINT_EVERY` |

## Dropped or off

| Change | Result |
|---|---|
| Cache fills on the second queue after the token (`ASYNC_FILL`) | 23 instead of 27 tok/s: the copies slow down the running token. Removed |
| 10, 14 or 16 threads | same as 12 |
| Higher process priority | no effect |
| Refill of the expert cache right after a prompt | 28.5 tok/s with and without. Removed |
| PolyStrata instead of llama.cpp | About 160 tok/s prompts and 22 generation at 120K with the user's kernels for the Vega, against 250 and 28. The first test (70) had a broken build |
| Backend sampling (`-bs`) | no effect |
| Driver events for the wait of the GPU | no time limit: a killed server could have reset the card. Replaced by a shader with a limit |

## Bugs of llama.cpp found on the way

- Vulkan compute buffer: a graph that is 2 MB larger frees and allocates about 900 MB again. The new block can land in system memory, and the
  ubatch takes 10 to 17 s instead of 6 s.
- With a full checkpoint list the oldest is dropped, so 32 short turns lose all checkpoints of the earlier context.

## Corrections

- "27 tok/s is a hardware limit" (yesterday) was wrong. Reading the weights takes 13.4 ms, the rest was overhead that could be removed.
- Skipping empty expert slots was dropped yesterday as useless. It helps, but only since the GPU does not wait for the CPU any more.

# Third run: faster prompts (31 December 2026)

Branch `phase6-packed-prompt`. Same context, cache type and RAM as the second run. Old is `wt/bin-serve` with its settings, new is this branch with the settings of `bench/serve.sh`.

| At 120K | Old | New |
|---|---|---|
| Prompt, 9216 new tokens, 3 rounds in turns | 249 to 250 tok/s (one round with heat pauses left out) | 428 to 430 tok/s |
| Generation, expert cache warm | 29.1 to 29.5 tok/s | 32.9 to 33.1 tok/s |
| Generation, first text after loading a slot | 22.4 to 22.5 tok/s | 24.0 to 24.1 tok/s |
| 120162 tokens from an empty context | 434 s, 4 s of it paused | 268 s, 51 s of it paused |
| Quality: facts, KL divergence from f16 | 24/24, 0.00105 +/- 0.00022 | 24/24, 0.00103 +/- 0.00019 |

The pauses are those of `bench/gpurun.sh` at 85 C (junction). `bench/serve.sh` has no such limit.

The last two rows of "New" were measured with a CPU share of 0.85, because `bench/needle.sh` sets it itself. `bench/serve.sh` uses 0.97, and the facts were not tested with that.

Through `neptune.service` with coding agents (31 December, partly the agent test below, 99 answers of 100 tokens or more, contexts up to 72,000 tokens) generation was 13.2 to 34.4 tok/s, median 29.5. Prompts of 10,000 new tokens or more were read at 446 to 529 tok/s.

## Kept

| Change | Effect | Switch |
|---|---|---|
| Gated delta net of a prompt in two nodes, the state in place, no `CONCAT` and `PAD` | 405 -> 435 tok/s at micro-batch 3072 | `LLAMA_NEMOCHONK_SCAN=0` |
| Micro-batch 3072 with `-b 6144` | 370 -> 405 tok/s. With `-b 4096` each batch is cut into 3072 + 1024 and most of the gain is lost | `-ub`, `-b` |
| Experts of a prompt in two nodes with F16 between them | compute buffer 976 -> 647 MiB at micro-batch 2048, 2 to 3% faster | |
| Experts in the part of the compute buffer that only prompts use | 271 more experts, hits 36 -> 42%, generation 30.8 -> 31.5 tok/s | `LLAMA_MOE_CACHE_BORROW` |
| `LLAMA_CHECKPOINT_EVERY=9216` in `serve.sh` | a multiple of the micro-batch, so that checkpoints do not cut chunks | |

Micro-batch 3328 gives 436 to 439 tok/s, which is not worth the VRAM. In `gdp_scan` a column of the state is split over 16 invocations: with 8 only one wave fits on a SIMD, and the step takes 10.0 instead of 5.3 ms.

A restart was checked with probabilities (60000 tokens): the KL divergence after it is 0.0002 to 0.0005, the same as for a repeated question without a restart.

`bench/deep.py` repeated a disturbed prompt run without going back to the depth first, so the server had all tokens and the result was about 24 tok/s. Fixed. 10 such rows are in `results-deep.csv` (`new_n` 4).

Fan curve in LACT, edge sensor: 40: 0.3, 50: 0.4, 58: 0.65, 64: 0.85, 70: 1.0 (before: 50: 0.35, 60: 0.5, 74: 0.8, 85: 1.0). `bench/reuse.py 60000` with the limit of 85 C: 30 -> 2 pauses, first question 135 -> 120 s, hottest junction 86 C, 4400 rpm.

## Agents with this model

One small task (three bugs, then a new method with a test), 3 rounds with thinking `high`, 2 for pi without extensions. All results were correct.

| | First request | Requests | Time for both steps |
|---|---|---|---|
| pi without extensions and skills (`pi-nano`) | 1,300 tokens | 8 to 9 | 63 to 73 s |
| dsh, headless profile without other plugins | 6,100 tokens | 16 to 21 | 101 to 150 s |
| pi with all extensions of the user | 12,000 tokens | 25 to 39 | 232 to 282 s |

# Fourth run: agent sessions (1 January 2027)

Branches `phase7-sparse-down` (build 1) and `phase7-short-prompts` (build 2, on top of build 1). The ideas come from public pull requests, the code is our own:
Pyroclast 180 and RustingStrata 702 (its licence is not MIT, no code of it was used).

`bench/replay.py` repeats a recorded session of a coding agent: 20 requests, 16,983 tokens read, 4632 written, context up to 21,596. Mean of 3 rounds in turns, and of 2 without n-gram drafts:

| | Total | Read | Written | Total without drafts |
|---|---|---|---|---|
| Before (`wt/bin-serve`, 3a389d474) | 215.6 s | 64.9 s | 30.8 tok/s | 175.4 s |
| Before, with the settings of build 1 | 209.3 s | 64.1 s | 31.9 tok/s | |
| Build 1 | 202.6 s | 64.1 s | 33.5 tok/s | 167.2 s |
| Build 1 and 2 | 190.5 s | 46.5 s | 32.2 tok/s | 149.4 s |

The drafts depend on the text, and the text on rounding: build 1 had 723 accepted drafts, both builds together 302. Without drafts both write 33.0 tok/s.

| At 120K, 2 rounds in turns | Before | Build 1 |
|---|---|---|
| Generation, expert cache warm | 31.7 tok/s | 34.2 tok/s |
| Prompt, 6144 new tokens | 455 tok/s | 454 tok/s |

| Quality | Facts | KL divergence from f16 |
|---|---|---|
| Before | 24/24 | 0.00103 +/- 0.00019 |
| Build 1, settings of `serve.sh` | 24/24 | 0.00094 +/- 0.00016 |
| Build 2, micro-batch 1536, so that all 120,000 tokens take the new path | 24/24 | 0.00105 +/- 0.00021 |

## Kept

| Change | Effect | Switch |
|---|---|---|
| The CPU stores the down experts by column and does not read the columns of zeros | CPU part 636 -> 417 us for 10 experts with 13% of the activations not zero, results identical bit by bit, no extra RAM | `LLAMA_MOE_CACHE_DOWN_COLUMNS=0` |
| CPU share 0.99 instead of 0.97, 16 threads instead of 12 | about 1% alone, fewer copies to the card | `--moe-cache-cpu-share`, `-t` |
| Prompts of 9 to 1800 tokens: route first, the CPU computes the experts of few tokens, the others are copied, the card runs the mixer meanwhile | 253 tokens 3.4 -> 1.0 s, 541 tokens 3.8 -> 1.6 s, 1482 tokens 4.1 -> 3.0 s | `LLAMA_MOE_CACHE_ROUTE` |
| `LLAMA_CHECKPOINT_EVERY=6144` | checkpoints are made at the end of a batch, so 9216 gave one every 12288 tokens. An edit in the middle of 24,000 tokens: 47 -> 35 s | |

Above 1800 tokens the work buffer has no room for the copied experts, and all experts are streamed as before.

## Looked at

- The first batch of each size from 2 to 8 tokens takes about 0.5 s after a start of the server: the driver compiles shaders. It happens once.
- `bench/cpu_moe` measured with activations of zero until now, because the table for half floats was not initialised. The old kernel reads everything in any case, so its numbers stay valid.
- llama.cpp 33745 is in our base. MTP is slower than no draft (see `logs/spec-s*.log`): a round of two tokens takes 60.5 ms against 32.8 ms for one, so it needs 84% accepted drafts, code has 77%.
