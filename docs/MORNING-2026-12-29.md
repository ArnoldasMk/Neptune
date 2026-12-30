# Morning report, 29 December 2026

All numbers are measured unless marked "estimate". The runs took place while other programs used 1 to 9 CPU cores.

## 1. Result

| | Baseline (command of the brief) | Best | Gain |
|---|---|---|---|
| Generation | 10.8 tok/s | **19.7 tok/s** | 1.8x |
| 4K prompt | 22 tok/s | **167 tok/s** | 7.5x |

Start it with `bench/serve.sh` (port 8080; needs about 95 GB of free RAM and nearly all VRAM of the Vega).

- Five alternating rounds confirmed 18.2 tok/s and 167 tok/s. A later change added 3% to generation (faster in 11 of 12 pairs).
- `-ub 2048` reads prompts at 187 tok/s, but generation drops to 17.8. The first long prompt after a start runs at only about 107.
- The old targets (30-45 and 400-600 tok/s) were not reached and look out of reach on this card. The brief has new ones.

## 2. Where the time goes (50 ms per token)

GPU work the CPU has to wait for: 28 ms. CPU computing missing experts: 13 ms. After the last expert layer, with sampling: 6.5 ms.
Rest: 3 ms. In the baseline it was 48 ms CPU, 23 ms waiting for the GPU, 17 ms copies, 8 ms rest.

## 3. What worked, failed, and was not attempted

- **Worked:** pinned loading, larger micro-batches, the expert cache inside the GPU graph (#34968), a new expert kernel for this CPU,
  experts split over both memory nodes, lighter GPU-to-CPU signals, Tensor Vega 0003 (+1.3% on prompts).
- **Failed:** skipping empty expert slots, 2 MiB pages, using all four dies, more than 16 threads, micro-batch 4096.
- **Not attempted:** `-ngl 0` runs, GCC against Clang, uploads that overlap GPU compute, most Tensor Vega patches (reviewed only).
  The cache simulation stops at 2 GB. The 12K prompt has no baseline: one run would have taken about 9 minutes.

## 4. Quality and incidents

- **Quality is unchanged as far as tested.** Texts differ from the baseline after some tokens, because GPU and CPU round differently.
  Against 32-bit GPU arithmetic, both are equally close (KL divergence 0.0067 and 0.0068, +/- 0.0002). Tool calls and code: 9 of 9 passed.
- **No GPU fault** in the kernel log. Hottest edge reading 67 C, hottest junction reading 87 C.
- **Corrected later:** the brief says to pause above 85 C. The junction sensor was above it in 7 of 3,825 samples (5 seconds apart), in
  three runs, never more than two samples in a row. I did not pause, because my script only watched the edge sensor. It now pauses for
  every sensor. Memory temperature was not logged that night.
- I lost about 15 minutes to a wait command that never ended.

## 5. Branches for review (nothing pushed, nothing merged into `neptune`)

| Branch | Measured gain | Tests |
|---|---|---|
| `neptune-next`: everything in "Best" | 1.8x and 7.5x in total | cache 23 of 23, kernel 102 of 102 |
| `phase3-tensor-vega` | prompts +1.3% | matrix operations 5478 of 5478 |
| `phase2-vulkan-cache` (#34984 alone) | generation 10.4 -> 15.3 | cache 13 of 13 |
| `phase2-skip-slots` | none, drop it | same text in 10 of 10 prompts |

## 6. Decisions for you

1. **Check the RAM.** Linux sees 7 of 8 modules (224 GB): slot "Channel A, DIMM 1" reads as empty. That would explain why
   part of node 0 is about 25% slower (measured). Is a module missing or loose? The RAM also runs at 2400 MT/s although the modules are sold as 3200. I recommend fixing the slot first.
2. **Merge `neptune-next` into `neptune`?** I recommend yes, after you have used it for a day.
3. **Next step?** I recommend letting the idle CPU load the next layer's experts in advance: 3 to 5 ms less per token (estimate).
4. **`polystrata-qwen4.service` is still off.** It cannot run next to Neptune, both need the whole Vega.
