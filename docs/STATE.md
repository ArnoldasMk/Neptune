# State of the overnight run (read this first after a restart)

Deadline: 13:30 on 2026-12-29. Start the write-up (track D) at 12:45.
The user approved: model download, unattended GPU tests. `polystrata-qwen4.service` was off before the run and stays off.

## Done

- Phase 0: `docs/hardware.md`
- Model downloaded to `models-local/`, checksums verified
- Benchmark and quality scripts: `bench/`
- First baseline with the command of the brief, `-ub 256`: 10.2 tok/s generation, 22.7 tok/s on a 4K prompt
- `phase2-vulkan-cache` (#34984) builds, 13 of 13 supported cache tests pass
- `phase2-cpu-share` (#34968) builds, 23 of 23 supported cache tests pass
- `phase3-split-submit`: committed, not benchmarked
- Tensor Vega review: `docs/tensor-vega-review.md`

## Next

1. Sweeps (track A4): threads, cache size, CPU share, load mode, micro-batch
2. Profile, then the 5x confirmation
3. Benchmark the phase 2 branches

## How to resume

```
bench/preload.sh                      # model into RAM, interleaved over nodes 0 and 2 (1 minute)
T=16 UB=256 bench/run.sh TAG gen,4k 3 . --            # main tree; use wt/p2, wt/p2s or wt/p3 for the branches
bench/build.sh $PWD/wt/p2             # rebuild a branch
bench/quality.py compare base NAME    # after bench/quality.py save NAME -- <server command>
```

- If `logs/GPU_STOP` exists, a GPU fault happened: no more GPU work tonight.
- Never wait with `pgrep -f <text>`: it matches its own shell. Use process IDs.
- Worktrees: `wt/p2` (phase2-vulkan-cache), `wt/p2s` (phase2-cpu-share), `wt/p3` (phase3-split-submit)
