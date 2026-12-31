#!/bin/bash
# usage: bench/cpu_moe/run.sh [threads] [gap us] [split]    needs 7 GB of memory. KERNEL= another version of neptune-mxfp4.c
cd "$(dirname "$0")/../.." || exit 1; O=/tmp/cpu_moe; mkdir -p $O; K=${KERNEL:-ggml/src/ggml-cpu/arch/x86/neptune-mxfp4.c}; B=build/bin
I="-Iggml/include -Iggml/src -Iggml/src/ggml-cpu"
gcc -O3 -march=native -ffast-math -fno-finite-math-only -D_GNU_SOURCE $I -c $K -o $O/k.o && g++ -O3 -march=native -std=c++20 $I bench/cpu_moe/b.cpp $O/k.o -o $O/b -L$B -lggml-cpu -lggml-base -Wl,-rpath,$PWD/$B -lpthread || exit 1
exec $O/b "$@"
