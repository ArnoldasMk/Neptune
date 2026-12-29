# State (read this first after a restart)

The overnight run of 2026-12-29 is finished. Report: `docs/MORNING.md`. Nothing is running.

## Done

- Phase 0 and 1: `docs/hardware.md`, `docs/results.md`, `docs/decisions.md`
- Phase 2: #34984 on `phase2-vulkan-cache`, #34968 on `phase2-cpu-share`
- Phase 3: job splitting on `phase3-split-submit`, Tensor Vega review in `docs/tensor-vega-review.md`, patch 0003 on `phase3-tensor-vega`
- Phase 4: expert kernel on `phase4-avx2`, experts split over the NUMA nodes on `neptune-next`
- Everything that helped is on `neptune-next` (worktree `wt/next`). It is not merged into `neptune`

## Open

- `-ngl 0` runs and the compiler comparison (track B2, B3)
- Overlap uploads with GPU compute for prompts (phase 3.2)
- Prefetch of predicted experts by the idle CPU (`docs/ideas-veltra-strata.md`)
- Why the first long prompt after a start is slower (107 against 167 tok/s)
- `GGML_VK_HOST_CALL_EVENTS=2` is written but not tested. It can cause a GPU reset if the server is killed: only with the user present

## How to work with it

```
bench/serve.sh                              # best configuration on port 8080
bench/preload.sh                            # spreads the model over nodes 0 and 2, before every baseline (memory-mapped) run
T=16 UB=256 bench/run.sh TAG gen,4k 3 . --  # timed run; the 4th argument is the tree: . or wt/next, wt/tv, wt/p2 ...
bench/build.sh $PWD/wt/next                 # rebuild a tree
bench/quality.py save NAME --env K=V -- <server command> ; bench/quality.py compare base NAME
python3 bench/report.py                     # rebuilds the table in docs/results.md
```

- If `logs/GPU_STOP` exists, a GPU fault happened. Read it before any GPU work.
- Loading with `-lm none` moves the page cache to node 0 over time. Run `bench/preload.sh` again before a baseline.
- Never wait with `pgrep -f <text>`: it matches its own shell.
