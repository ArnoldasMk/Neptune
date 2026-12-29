#!/bin/bash
# usage: bench/trace.sh <tree>    records the routing of 512 generated tokens for 4 prompts into bench/raw/trace-*.bin
cd "$(dirname "$0")/.." || exit 1
tree=${1:-.}; M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
for p in code chat prose longdoc; do
  rm -f bench/raw/trace-$p.bin
  LLAMA_MOE_CACHE_TRACE=$PWD/bench/raw/trace-$p.bin numactl --cpunodebind=0,2 --interleave=0,2 $tree/build/bin/llama-server -m $M -ngl 99 -cmoe -fa on \
    -c 32768 -ctk q8_0 -ctv q8_0 -np 1 -t 16 --numa numactl -ub 512 -lm none --moe-cache-mib 1024 --port 8915 > logs/trace-$p.server.log 2>&1 & S=$!
  for i in $(seq 200); do curl -sf http://127.0.0.1:8915/health > /dev/null && break; kill -0 $S || exit 2; sleep 1; done
  python3 - $p <<'P'
import json,sys,urllib.request
p=sys.argv[1]; post=lambda path,b: json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8915'+path,data=json.dumps(b).encode(),headers={'Content-Type':'application/json'}),timeout=900))
if p=='longdoc': prompt=post('/tokenize',dict(content=open('bench/data/long.txt').read()))['tokens'][:4096]
else: prompt=open(f'bench/data/short_{p}.txt').read()
r=post('/completion',dict(prompt=prompt,n_predict=512,temperature=0,seed=1,cache_prompt=False,ignore_eos=True)); print(p,r['timings']['predicted_n'],'tokens')
P
  kill -INT $S; wait $S
done
