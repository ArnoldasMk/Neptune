#!/bin/bash
# usage: bench/run.sh <tag> <tests> <runs> <build dir of the tree> [K=V ...] -- [extra server args]
# Common part of every Neptune server run. NC= nodes for CPUs, T= threads, UB= micro-batch, LM= load mode, PRE= command prefix.
cd "$(dirname "$0")/.." || exit 1
tag=$1 tests=$2 runs=$3 tree=$4; shift 4
envs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=(--env "$1"); shift; done; shift
M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
PRE=${PRE-numactl --cpunodebind=${NC:-0,2} --interleave=0,2}
exec bench/gpurun.sh ${TMO:-2400} "$tag" python3 bench/bench.py --tag "$tag" --tests "$tests" --runs "$runs" --max-wait ${WAIT:-60} "${envs[@]}" -- \
  $PRE $tree/build/bin/llama-server -m $M -ngl 99 -cmoe -fa on -c ${CTX:-32768} -ctk q8_0 -ctv q8_0 -np 1 --jinja \
  -t ${T:-16} --numa ${NUMA:-numactl} -ub ${UB:-256} ${LM:+-lm $LM} "$@"
