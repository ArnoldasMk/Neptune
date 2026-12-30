#!/bin/bash
# usage: bench/stock.sh [rounds]         stock llama.cpp with its best settings against Neptune, alternating (default 5 rounds, 3 minutes each)
#        bench/stock.sh brief [rounds]   stock llama.cpp with the command of the brief and 128K (default 2 rounds, 2 minutes each)
#        bench/stock.sh sweep            settings of stock llama.cpp: micro-batch, expert cache, CPU share
# Stock is wt/stock (b13638 without changes), Neptune is wt/bin-serve. 120,000 tokens in the context, loaded from models-local/slots/next-120k.
# Every run is added to bench/results-deep.csv, the lines printed here also go to logs/stock.out.
cd "$(dirname "$0")/.." || exit 1
S="--load next-120k --depths 120000 --runs 2 --new 2048 --gen 96"
one(){ rm -f logs/$1.log; tag=$1; shift; "$@" > /dev/null 2>&1; echo "$(date +%H:%M) $tag | $(grep -E ' gen | prompt |exited' logs/$tag.log | grep -v '^###' | sed -E 's/ +sclk.*other/ other/;s/ sha.*//' | tr -s ' ' | tr '\n' '|')" | tee -a logs/stock.out; }
best(){ STOCK=1 KEEP=0 T=16 UB=$1 MIB=$2 SHARE=$3 TMO=1500 one $4 bench/drun.sh $4 wt/stock $S; }
ours(){ UB=2048 MIB=1634 SHARE=0.85 TMO=900 one sk-ours bench/drun.sh sk-ours wt/bin-serve $S LLAMA_MOE_CACHE_STREAM=256 LLAMA_NEMOCHONK_ATTN_CHUNK=512; }
case "$1" in
  sweep) best 1024 1000 0 sk-a; best 1024 1000 0.5 sk-b; best 512 1500 0 sk-c; best 1024 1000 0.75 sk-d ;;
  brief) bench/preload.sh > /dev/null 2>&1
    for r in $(seq ${2:-2}); do one sk-brief bench/gpurun.sh 2400 sk-brief python3 bench/deep.py --tag sk-brief ${S/2048/1024} -- numactl --cpunodebind=0,2 --interleave=0,2 \
      wt/stock/build/bin/llama-server -m models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -cmoe -fa on -c 131072 -ctk q8_0 -ctv q8_0 \
      -np 1 --jinja -t 16 --numa numactl -ub 256; done ;;
  *) for r in $(seq ${1:-5}); do best 1024 1000 0 sk-best; ours; done ;;
esac
