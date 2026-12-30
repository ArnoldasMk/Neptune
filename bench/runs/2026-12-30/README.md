# Runs of 29 and 30 December 2026

Copies of the one-off scripts (`*.sh`), their short results (`*.out`) and the logs of the runs (`*.log`, without server logs and profiles over 150 KB).
They are a record, not tools: many use old branches in `wt/` that may be gone. To repeat something use the scripts in `bench/`, see `docs/MORNING.md`.

- `refill-dropped.patch`: refill of the expert cache after a prompt, no gain.
- `polystrata/`: the test of PolyStrata, dropped. **Do not run it: it uses `/mnt/SamsungSSD`, a disk that is failing.** `build.sh` was never run from start to end.
