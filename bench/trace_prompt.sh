#!/bin/bash
# usage: bench/trace_prompt.sh <tree>    records the routing of prompts of 4096 tokens (small ubatches, so that the cache looks up every expert) into bench/raw/ptrace-*.bin
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1; case $PWD in */wt/*) cd ../..;; esac
tree=${1:-.}; M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
for p in deep code; do
  rm -f bench/raw/ptrace-$p.bin
  LLAMA_MOE_CACHE_TRACE=$PWD/bench/raw/ptrace-$p.bin numactl --cpunodebind=0,2 --interleave=0,2 $tree/build/bin/llama-server -m $M -ngl 99 -cmoe -fa on \
    -c 8192 -ctk q8_0 -ctv q8_0 -np 1 -t 16 --numa numactl -ub 32 -lm none --moe-cache-mib 1634 --port 8915 > logs/ptrace-$p.server.log 2>&1 & S=$!
  for i in $(seq 200); do curl -sf http://127.0.0.1:8915/health > /dev/null && break; kill -0 $S || exit 2; sleep 1; done
  python3 - $p <<'P'
import json,sys,urllib.request
post=lambda path,b: json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8915'+path,data=json.dumps(b).encode(),headers={'Content-Type':'application/json'}),timeout=900))
f={'deep':'bench/data/deep.txt','code':'src/llama-moe-cache.cpp'}[sys.argv[1]]
t=post('/tokenize',dict(content=open(f).read()))['tokens'][:4096]
r=post('/completion',dict(prompt=t,n_predict=1,temperature=0,cache_prompt=False)); print(sys.argv[1],r['timings']['prompt_n'],'tokens',r['timings']['prompt_per_second'])
P
  kill -INT $S; wait $S
done
