# Project Neptune

You are the lead engineer on Neptune, a fork of llama.cpp tuned for one specific PC. The goal is to run Mistral 5 Nano (95B MoE) as fast as this hardware allows, without changing the model's output quality.

You are working on the target PC. Measure before you optimise, and let the measurements decide what gets written.

## Hardware and system

- CPU: Threadripper 2990WX, 32 cores / 64 threads, Zen+ (`znver1`), AVX2 only, no AVX-512. Zen+ splits 256-bit operations into two halves.
- CPU layout: four dies of 8 cores. Only nodes 0 and 2 have memory. The other two dies reach RAM through a neighbouring die and only slow the experts down. CPUs 22 and 54 are reserved for NVIDIA interrupts.
- RAM: 224 GB DDR4-2400 in 7 of 8 slots (measured 2026-12-29; it was meant to be 256). Slot `CHANNEL A / DIMM 1` is empty, so part of node 0 runs on one channel. Reads reach 37 to 45 GB/s. Details: `docs/hardware.md`.
- GPU: Radeon RX Vega 56, 8 GB HBM2 (Vega 10, gfx900), PCIe 3.0 x16. It has fast FP16, but no integer dot product and no cooperative matrices.
- Board: ASRock X399 Taichi
- OS: Gentoo Linux, Mesa/RADV. Use the Vulkan backend, not ROCm.

## Model

- Mistral 5 Nano, released as `NemoChonk-Nano-95B-A7B-Preview`: 95.2B total, about 6.7B active
- 512 experts, 10 routed per token plus 1 shared
- Starting file: Unsloth `UD-Q4_K_XL` GGUF, 53.4 GB, of which 47.9 GB is experts in MXFP4. All other matrices are Q8_0
- 40 layers: 28 with experts, 8 with attention and a K/V cache, 32 recurrent. One expert is 3.34 MB
- Needs llama.cpp b13465 or newer
- Do not use 1-bit or 2-bit quants. They reportedly break diffs and tool calls.

## Targets

Measured on 2026-12-29. "Next" values are estimates.

| | First baseline | Now (`neptune-next`) | Old target | Next |
|---|---|---|---|---|
| Generation | 10.8 tok/s | 19.8 tok/s | 30-45 tok/s | 22-25 tok/s (estimate) |
| 4K prompt | 22 tok/s | 167 tok/s, 187 with micro-batch 2048 | 400-600 tok/s | 250-300 tok/s (estimate) |

The old targets are out of reach on this card without a new idea. For generation, the GPU's own part of a token takes 28 ms, so even
experts that cost nothing would give about 27 tok/s. For prompts, GPU compute alone allows about 340 tok/s.

## Working theory (checked on 2026-12-29)

1. **Confirmed, with other numbers.** A token needs 0.94 GB of experts. RAM delivers 41 GB/s of scattered experts, not 60, so 23 ms.
   In the baseline the CPU needed 48 ms because its kernel waited for RAM, plus 17 ms for copies and 23 ms of waiting for the GPU.
2. **Confirmed.** A cache of 1.8 GB hits 41%. Uploading all other experts took 41 ms of a token. The CPU should compute most misses, but
   that only paid off after it got a faster kernel and experts split over both memory nodes.
3. **Only half of it.** Uploads take about 3 s per micro-batch. But GPU compute takes another 3 ms per token, so micro-batches above
   2048 no longer help.
4. **Not seen.** No GPU timeout up to micro-batch 4096, with the job size fix (Tensor Vega 0014) and a limit of 100 GFLOP per job above 1024.

## Prior work to review

| Source | Why it matters | Status when last checked |
|---|---|---|
| https://github.com/ggml-org/llama.cpp | Base project. Has `--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-cache-fit` and `scripts/moe-cache-tune.py` | Active |
| https://github.com/ggml-org/llama.cpp/pull/34984 | Moves expert-cache lookup and fill into the Vulkan graph. A tester measured 41% less time per token on an RX 7800 XT. Needs `shaderInt64` and `bufferDeviceAddress` | Draft, unmerged |
| https://github.com/ggml-org/llama.cpp/pull/34968 | Same, plus the CPU computes a share of the misses. Probably the best fit for this PC | Draft, unmerged |
| https://huggingface.co/Elorenzojr/Tensor-Vega | Vulkan shaders developed on a Vega 56. MIT. Patches b13638 | Author had repeated GPU hangs, cause unproven |
| https://github.com/ggml-org/llama.cpp/pull/27986 | NUMA mirroring: a copy of the weights on each node | Unmerged. About tied with warmed-up `--numa distribute` in its own tests |
| https://github.com/MrRetslav/veltra-public | AVX2 MoE kernels. Apache-2.0. CPU only, no NUMA support mentioned | Young project, claims not independently checked |
| https://github.com/Niko1221/Strata | Expert caching and large-chunk prompt ideas. Uses CUDA/HIP, so its GPU code does not port directly to Vulkan | Active |

Check the current state of each before relying on it. If a pull request has been merged, use the merged version.

## Rules

- Benchmark before and after every change. Keep a change only if the gain is repeatable and larger than the noise.
- One change per commit. Put every optimisation behind a flag or environment variable so it can be switched off.
- Do not gain speed by changing the output. No dropped experts and no silently lower precision.
- Keep MTP / speculative decoding off by default. With experts in RAM it made this model 2-3x slower in others' tests.
- Read third-party code before building or running it. Keep licence and copyright notices for anything you copy.
- Ask the user before using `sudo`, installing packages, changing kernel or driver settings, or downloading more than 5 GB.
- Before the first GPU stress test, tell the user to save their work, because a GPU hang may need a power cycle.
- After every GPU run, check the kernel log for `ring .*timeout`, `GPU reset` and `page fault`. If one appears, stop, record the exact command and report it. Do not retry in a loop.
- Do not invent numbers. If you did not measure something, label it an estimate.
- Check flag names against `llama-server --help` for the build you are using.

## Overnight run

The user will be asleep, so nobody can answer questions or power-cycle the PC. This section overrides the phase order and stop points below for this run only. The other rules still apply.

### Before the user leaves

Do this first, in the first few minutes. Send one message containing everything you need from them:

- Any packages to install, with the exact command
- Permission to download the model (about 53 GB), with the exact file and destination, if it is not already on disk
- Confirmation that their work is saved and that unattended GPU tests are allowed
- Confirmation that the PC will not suspend
- Which model is running you. If it runs on this PC, it uses the same GPU, RAM and CPU as the benchmarks, so timings will be wrong and VRAM may run out. In that case do tracks B, C and D only, and leave timed tests for later.

If something is not approved, skip the work that needs it. Do not look for a way around it.

### Allowed without asking

- Read, build and benchmark inside the project folder
- Clone the repositories listed in this brief and read the pull requests
- Write engine code for phases 2 to 4 on separate branches, even before the user has seen phase 1
- Make local commits

### Not allowed overnight

- `sudo`, system packages, kernel, driver, firmware, overclocking or fan settings
- Rebooting, or changing or deleting anything outside the project folder
- Merging experiments into the main branch
- Pushing code, or posting issues or comments anywhere
- Stopping programs you did not start

### If something goes wrong

- **GPU timeout, reset or page fault:** stop all GPU work for the night. Save the command and kernel log, then carry on with CPU-only tasks. If you cannot read the kernel log without `sudo`, treat any device-lost error, frozen command or garbage output the same way.
- **Heat:** log CPU and GPU temperatures during long runs if sensors are readable. Pause if the CPU stays at its limit or the GPU goes above 85 C.
- **Disk:** keep at least 50 GB free.
- **Stuck:** after three failed attempts or 60 minutes on one problem, write down what you know and move to the next task.
- **Every command that could hang gets a timeout.**

### Order of work

Work through track A in order. Use tracks B and C while GPU work is blocked. Never compile or run other heavy jobs during a timed benchmark. Finish with track D whatever happens.

**Track A: measurements (needs the GPU)**

1. Phase 0 checks.
2. Phase 1 benchmark script, then a first baseline with safe settings (micro-batch 256).
3. Save the quality reference: greedy outputs for 10 fixed prompts, and perplexity on a fixed text.
4. Phase 1 sweeps, in this order: threads and pinning, cache size, CPU share, load mode, micro-batch. Leave micro-batches above 1024 until last because they carry the most hang risk.
5. Profile the best configuration.
6. Repeat the best configuration and the first baseline 5 times each, alternating them, to confirm the gain is real.

**Track B: CPU-only investigation**

1. NUMA microbenchmark: bandwidth and latency from each die to each memory node, and the best thread count for reading 0.9 GB scattered in expert-sized blocks.
2. CPU-only model runs with `-ngl 0`: threads, pinning, interleave versus first-touch.
3. Compiler comparison for the CPU backend: GCC and Clang if both are installed, `-O2` versus `-O3`, `-march=znver1`. Never use `-ffast-math`.
4. Expert routing traces: log which experts are chosen per layer on coding, chat and long-document prompts. Then simulate LRU, LFU and a fixed hot set for cache sizes from 1 to 3 GB, and report hit rates. This shows how much phase 2 can gain before anyone builds it.
5. A microbenchmark of the current AVX2 expert kernel for this quant, on 1, 8, 16 and 32 threads.

**Track C: code, one branch each**

1. `phase2-vulkan-cache`: port #34984, get it to compile, run `test-backend-ops`, then benchmark if the GPU is still allowed.
2. `phase2-cpu-share`: add #34968 on top, and test shares of 0.5, 0.8 and 0.95.
3. `phase3-split-submit`: split long GPU jobs so that each stays under about 0.5 seconds, with a switch to turn it off.
4. `phase3-tensor-vega`: review all 14 patches. For each, write what it does, whether it applies to this model's weight format and attention layout, and its hang risk. Port only the safest useful one. Do not apply patches 10 to 13 overnight, because the author linked them to hangs.
5. `phase4-avx2`: a prototype Zen+ expert kernel, only if track B shows the CPU kernel is slower than RAM can feed it. It must match the existing kernel's results in a unit test.

**Track D: write-up (reserve the last 45 minutes)**

1. Read the Veltra and Strata sources and list ideas worth borrowing, with file names, licence and expected benefit.
2. Update the time-per-token model with measured numbers, and correct the targets in this brief.
3. Write the morning report.

A finished, measured task is worth more than several half-finished ones. Finishing the whole list is not expected.

### Keep your state on disk

Update `docs/STATE.md` after every task: what is done, what is running, what is next, and the exact commands to resume. If you lose context or restart, read it first. Commit at least once an hour.

### Morning report

Write `docs/MORNING.md`, one page at most, with:

1. Best generation and prompt speed against the baseline, with the exact command to reproduce them
2. Where the time per token goes
3. What worked, what failed, and what was not attempted
4. Any GPU errors or other incidents
5. Branches ready for review, each with its measured gain and test results
6. Decisions needed from the user, with your recommendation

Mark every number as measured or estimated. If the night produced no speedup, say so plainly.

## Phases

### Phase 0: Check the machine

1. Record `lscpu`, `numactl -H`, RAM speed and populated channels, kernel and Mesa versions.
2. Identify which NUMA nodes have memory. They are probably 0 and 2, but confirm it.
3. Check Vulkan for `shaderInt64`, `bufferDeviceAddress`, `shaderFloat16`, 16-bit storage and `maxMemoryAllocationSize`.
4. Measure RAM bandwidth (STREAM or similar) with threads on the memory dies only, then on all four dies.
5. Measure host-to-GPU upload bandwidth, and confirm the card runs at PCIe 3.0 x16.

Move on when the model fits, the required features are known and the GPU is stable under a short load.

### Phase 1: Baseline

1. Pin a recent llama.cpp commit that works with Tensor Vega's base. Build with Vulkan and `-march=native`.
2. Write a benchmark script covering: a short prompt, a 4K prompt, a 12K prompt and 256 generated tokens. Use temperature 0, a fixed seed, at least 3 runs each, and report the median and spread. Save results as CSV with the commit and full command.
3. Start from this command, replacing the node numbers with the ones that have memory:

```
numactl --cpunodebind=0,2 --interleave=0,2 \
  ./build/bin/llama-server -m MODEL.gguf \
  -ngl 99 -cmoe -fa on -c 32768 -ctk q8_0 -ctv q8_0 -np 1 --jinja \
  -t 16 --numa numactl
```

4. Sweep, one variable at a time:
   - Threads: 8, 16, 24, 32, with and without the two dies that have no memory
   - Expert cache: off, `--moe-cache-fit`, and manual sizes
   - CPU share: 0, 0.5, 0.95
   - Micro-batch: 256, 512, 1024, 2048, 4096. Increase gradually and watch for GPU timeouts.
   - Load mode: memory-mapped, then pinned
5. Profile the best configuration. Split the time per token into CPU experts, GPU compute, transfers and synchronisation.

Move on when results repeat within about 5% and you can say where the time goes.

**In a normal session, stop here and report to the user before writing any engine code.** In the overnight run, continue on separate branches.

### Phase 2: Expert cache on Vulkan

1. Port #34984. Verify it, then measure it.
2. Port #34968 and tune the CPU share.

Keep it if generation is at least 15% faster and the output passes the checks below. If the required Vulkan features are missing on Vega 10, report that and propose an alternative.

### Phase 3: Prompt processing

1. Split long GPU jobs into shorter submissions so that large micro-batches stay well under the 2-second limit.
2. Overlap expert uploads with GPU compute.
3. Add Tensor Vega shaders one at a time. Drop any that is not faster or that causes a hang.

### Phase 4: CPU and NUMA, only if the profile points there

1. AVX2 expert kernels tuned for Zen+. Compare against Veltra's approach.
2. Try one copy of the experts on each memory node. With 224 GB of RAM, two copies (about 96 GB) are affordable.

## Correctness checks

Run these after every engine change:

- `test-backend-ops` for every operation you touched
- Greedy output compared with the baseline on at least 10 fixed prompts. Differences can come from harmless floating-point changes, so investigate them instead of ignoring them.
- Perplexity or KL divergence against the baseline on a fixed text
- A few coding prompts with tool calls. For these use temperature 1.0, `reasoning_effort` low and `--reasoning-budget 14000`. At its default effort this model can think until it runs out of tokens.

## Files to maintain

- `NEPTUNE.md`: this brief, updated when facts change
- `docs/hardware.md`: phase 0 results
- `docs/results.md`: every benchmark, including failed experiments
- `docs/decisions.md`: what was kept or dropped, and why
- `docs/STATE.md`: current progress and how to resume
- `docs/MORNING.md`: report from the overnight run
- `bench/`: scripts and raw CSV files

## Start now

1. Restate the goal in two or three sentences, and list anything in this brief you think is wrong or risky.
2. Give the user one read-only script for phase 0, or run it yourself if you have shell access.
3. Summarise what you find, then propose the exact phase 1 commands.
4. For the overnight run, send the "Before the user leaves" message, wait for the answer, then work through the tracks.

Outside the overnight run, do not start phase 2 until the user has seen the phase 1 results.
