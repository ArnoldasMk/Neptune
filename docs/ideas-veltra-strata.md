# Ideas worth borrowing from Veltra and Strata

Read on 2026-12-29: `MrRetslav/veltra-public` (Apache-2.0) and `Niko1221/Strata` at 464a7bd (MIT). Nothing was copied from either.
The benefits are estimates for this PC unless a measurement is named. If code is copied later, keep the notices:
Apache-2.0 also asks for a note of the changes.

## Veltra (CPU only, no NUMA placement)

| Idea | Where | Expected benefit here |
|---|---|---|
| One parallel region for a whole expert block, threads steal row pieces | `engine/apex_moe.h` (`LB_APEX_FLOW`) | We reached the same design on our own (`ggml_neptune_moe_run`). It took the CPU part of a layer from 736 to 473 us, together with NUMA placement (measured) |
| `down` of an expert starts when its own `up` is finished, not when all are | `engine/apex_moe.h` (`LB_APEX_FLOW`) | We wait once for all experts. Saves part of that wait, perhaps 20 to 50 us a layer (estimate) |
| Eight rows are reduced together, no horizontal sum per row | `engine/nibble_gemv.h`, `nibble_gemv.cpp` | Small: our kernel is limited by RAM, not by arithmetic |
| Idle threads prefetch weights of the next step | `engine/hybrid_forward.cpp` (`pool_.prefetch_async`), `LB_APEX_PREFETCH` | See the next table, the same idea with prediction is worth more |
| Weights stored in tiles of 64 rows | `docs/bitplane_spec.md` | Needs another copy of the experts in a new layout. Not now |

Its claim of 4.4 times llama.cpp is for another model and other formats. We did not check it.

## Strata (CUDA and HIP; has an engine for this model)

| Idea | Where | Expected benefit here |
|---|---|---|
| While the GPU works, the CPU predicts the next layer's experts with a small copy of the router and loads them into its caches | `docs/CPU_PREFETCH.md`, `src/kernels/cpu/idle_prefetch.cpp` in the local clone `~/Clones/Strata-numa` (idea from Basalt, MIT) | **The most promising next step for generation.** The CPU is idle for about 1.1 ms per layer, and its kernel is 2 to 3 times faster on data in cache. If half of the misses are predicted: about 3 to 5 ms less per token (estimate) |
| Signals through mapped memory instead of a stream synchronisation per layer | `engine/src/nemochonk/nc_engine.cu` (event pipeline, `nc_wait_flag_ge`) | Same idea as our branch `phase2-call-events` |
| Prompt experts go through two staging buffers in turn, so the upload of one layer overlaps the compute of another | `engine/src/nemochonk/nc_engine.cu` (ping-pong staging) | **The most promising next step for prompts.** At micro-batch 1024 uploads take about 4.4 of 6.1 s (from the measured upload speed). Full overlap would save up to 1.7 s, 28% |
| Prompt chunk size chosen from the free VRAM, 256 to 4096 | `engine/src/nemochonk/nc_engine.hpp` (`max_chunk`) | Convenience. Our sweep gives the value for this card |
| Context memory grows on demand, the expert cache uses the rest | `--kv-grow`, `docs/VRAM_ELASTIC.md` | Small: this model has a K/V cache in 8 of 40 layers only |

Strata reports 758 tok/s for a 4K prompt and 72 tok/s generation for this model on one RTX 3090. That card has 24 GB, so most
experts fit in its cache. It is not a target for a card with 8 GB.
