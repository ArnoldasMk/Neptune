#!/bin/bash
# usage: bench/build.sh <source-dir> [build-dir-name] [extra cmake args]
S=$1; B=${2:-build}; shift; shift
cd "$S" || exit 1
export CCACHE_DIR=/home/armol/projektai/Neptune/logs/ccache CCACHE_BASEDIR=/home/armol/projektai/Neptune CCACHE_NOHASHDIR=1
nice -n 19 cmake -S . -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache "$@" > $B.cfg.log 2>&1 || { tail $B.cfg.log; exit 1; }
nice -n 19 ninja -C $B -j ${J:-28} llama-server llama-bench llama-perplexity test-backend-ops test-moe-cache-ops > $B.log 2>&1; rc=$?
tail -3 $B.log; exit $rc
