#!/bin/bash
# usage: bench/preload.sh [nodes]   (default 0,2)
# Drops the model from the page cache, then reads it back with its pages interleaved over the given nodes.
# Page cache pages stay on the node where they were first read, so numactl on the server alone does not move them.
cd "$(dirname "$0")/../models-local" || exit 1
N=${1:-0,2}
python3 - <<'P'
import os,glob
for f in glob.glob('*.gguf'):
    fd=os.open(f,os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
P
# make room on the target nodes: reclaimable cache of other files would push the pages to one node
for n in ${N//,/ }; do ../bench/raw/numa_map $n 34 $([ $n = 2 ] && echo 8 || echo 0) > /dev/null; done
for f in *.gguf; do numactl --interleave=$N cat "$f" > /dev/null; done
for n in 0 2; do awk -v n=$n '/MemFree|FilePages/{printf "node %s %s %.1f GiB\n",n,$3,$4/1048576}' /sys/devices/system/node/node$n/meminfo; done
