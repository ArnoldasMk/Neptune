#!/bin/bash
# usage: bench/vk_peak/read.sh    how fast the card reads its memory, stops at the first error
set -e
cd "$(dirname "$0")/../.."; O=/tmp/vkpeak; mkdir -p $O; g++ -O2 bench/vk_peak/b.cpp -o $O/peak -lvulkan 2>/dev/null
for n in ${LINES_:-1 2 4 8}; do glslc -O --target-env=vulkan1.2 -DLINE=$n bench/vk_peak/read.comp -o $O/read$n.spv; out=$($O/peak $O/read$n.spv ${LOOPS:-64} $((n*16)) 0); echo "$((n*16)) bytes per lane: $out" | sed 's/T lane-instructions/TB/'; done
