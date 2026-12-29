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
