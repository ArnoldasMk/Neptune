# State (read this first after a restart)

Second overnight run, 30 December 2026. New hard requirement: 128K context. Target of the user: 30 tok/s generation at 120K.
Work is on branch `phase5-128k` (worktree `wt/c128`), scripts and docs on branch `bench-2` (main folder). Nothing pushed, nothing merged.

## Done

- 224 GB of RAM noted everywhere. Memory test: 104 GiB, 20 passes, no error. RAM still runs at 2400 MT/s after XMP was turned off, as before
- Generation: host experts overlap with the mixer, device waits for the host with a limit, inputs in the command buffer, fused GDP and
  residual ops, faster sparse attention
- Prompts: compute buffer is no longer reallocated (that was the slow first prompt), experts streamed on a second queue, attention in chunks
- Context reuse: append, edit, restart work (`bench/reuse.py`). `LLAMA_CHECKPOINT_EVERY` for edits within a long message
- MTP works (head in `models-local/mtp-*.gguf`), but was slower than no draft so far

## Open

- MTP again with `LLAMA_MTP_DEFER` and the new balance, n-gram drafts on code edits
- Quality at 128K: `bench/needle.sh q8 wt/c128`, `KV=f16 bench/needle.sh f16 wt/c128`, `bench/needle.py compare f16 q8`
- Stock llama.cpp with its best settings against this branch, 5 alternating runs
- PolyStrata: the gfx900 port of the user has an older base without NemoChonk
- Slow 32 GB range of node 0

## Traps

- After the reboot the Vega is card2. Scripts find it by vendor
- Never `pkill -f` or `pgrep -f` with a text that is in the own command line. Kill by PID
- KiCad jobs of the user run at times. deep.py and spec.py wait and repeat disturbed runs
- Rebuilding a tree while a run uses it mixes versions: `bench/freeze.sh <tree> <name>` makes a copy
- If VRAM is over-full, the driver silently moves a buffer to system memory and everything gets 2 to 10 times slower. Look at `gtt_mib` in `logs/*.temps`
