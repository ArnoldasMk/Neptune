# State (read this first after a restart)

Second overnight run, 30 December 2026. New hard requirement: 128K context. Target of the user: 30 tok/s generation at 120K.
Work is on branch `phase5-128k` (worktree `wt/c128`), scripts and docs on branch `bench-2` (main folder). Nothing pushed, nothing merged.

## Done

- 224 GB of RAM noted everywhere. Memory test: 104 GiB, 20 passes, no error. RAM still runs at 2400 MT/s after XMP was turned off, as before
- Generation: host experts overlap with the mixer, device waits for the host with a limit, inputs in the command buffer, fused GDP and
  residual ops, faster sparse attention
- Prompts: compute buffer is no longer reallocated (that was the slow first prompt), experts streamed on a second queue, attention in chunks
- Context reuse: append, edit, restart work (`bench/reuse.py`). `LLAMA_CHECKPOINT_EVERY` for edits within a long message
- MTP works (head in `models-local/mtp-*.gguf`), but is slower than no draft. N-gram drafts are in `serve.sh`
- Stock against this branch, quality at 128K, refill of the cache after a prompt (no gain)

## Open

- Nothing is running. `docs/MORNING.md` has the results and the decisions the user has to make (merge, 30 tok/s, n-gram drafts)
- PolyStrata is dropped by the user, do not test it again

## Traps

- After the reboot the Vega is card2. Scripts find it by vendor
- Never `pkill -f` or `pgrep -f` with a text that is in the own command line. Kill by PID
- KiCad jobs of the user run at times. deep.py and spec.py wait and repeat disturbed runs
- Rebuilding a tree while a run uses it mixes versions: `bench/freeze.sh <tree> <name>` makes a copy
- If VRAM is over-full, the driver silently moves a buffer to system memory and everything gets 2 to 10 times slower. Look at `gtt_mib` in `logs/*.temps`
