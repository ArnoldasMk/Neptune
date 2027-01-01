# State (read this first after a restart)

Second overnight run, 30 December 2026. New hard requirement: 128K context. Target of the user: 30 tok/s generation at 120K.
Everything is merged into `neptune` (main folder) and tagged `neptune-128k-v1`. Nothing pushed. `wt/stock` is llama.cpp b13638 without changes,
`wt/bin-serve` the frozen build that `bench/serve.sh` and the benchmarks use. The user ended the optimising: about 28 tok/s is accepted.

Third run, 31 December: prompts 250 -> 429, generation 29 -> 33 tok/s at 120K, see the end of `docs/decisions.md`. Merged into `neptune`, not pushed.
`neptune.service` (systemd user unit, copy in `bench/service/`) runs `bench/serve.sh` on port 8080 from boot. It runs the frozen build `wt/bin-serve`.
Stop it before any benchmark: `systemctl --user stop neptune`. `polystrata-qwen4.service` no longer starts at boot, the two units stop each other.

Fourth run, 1 January 2027: an agent session takes 11.6% less time, see the end of `docs/decisions.md`. Branches `phase7-sparse-down` and `phase7-short-prompts` are merged into `neptune`, not pushed.
`wt/bin-serve` is this build. The one before is `wt/bin-serve-20261231`, to go back: `mv wt/bin-serve wt/bin-serve-new; mv wt/bin-serve-20261231 wt/bin-serve`, then restart the service. Compare builds with `bench/replay.py`.

## Done

- 224 GB of RAM noted everywhere. Memory test: 104 GiB, 20 passes, no error. RAM still runs at 2400 MT/s after XMP was turned off, as before
- Generation: host experts overlap with the mixer, device waits for the host with a limit, inputs in the command buffer, fused GDP and
  residual ops, faster sparse attention
- Prompts: compute buffer is no longer reallocated (that was the slow first prompt), experts streamed on a second queue, attention in chunks
- Context reuse: append, edit, restart work (`bench/reuse.py`). `LLAMA_CHECKPOINT_EVERY` for edits within a long message
- MTP (head in `models-local/mtp-*.gguf`) is the default of `serve.sh` since 2 January 2027. `--ngram` is the setup before it. VRAM is almost full with MTP (8150 of 8176 MiB):
  test each change of a buffer up to 131072 tokens
- Stock against this branch, quality at 128K, refill of the cache after a prompt (no gain)

## Open

- Nothing is running. The user wants to repeat the benchmarks after the RAM is fixed: section 6 of `docs/MORNING.md`
- PolyStrata with the user's Vega kernels was tested fairly on 30 December, see section 7 of `docs/MORNING.md`
- `/mnt/SamsungSSD` is failing: do not read, write or test it

## Traps

- After the reboot the Vega is card2. Scripts find it by vendor
- Never `pkill -f` or `pgrep -f` with a text that is in the own command line. Kill by PID
- KiCad jobs of the user run at times. deep.py and spec.py wait and repeat disturbed runs
- Rebuilding a tree while a run uses it mixes versions: `bench/freeze.sh <tree> <name>` makes a copy
- If VRAM is over-full, the driver silently moves a buffer to system memory and everything gets 2 to 10 times slower. Look at `gtt_mib` in `logs/*.temps`
