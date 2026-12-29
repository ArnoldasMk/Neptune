#!/bin/bash
# usage: UB=1024 bench/prof_prompt.sh <name> <tree> [K=V ...]    GPU time per operation while a 4096-token prompt is read
cd "$(dirname "$0")/.." || exit 1
name=$1 tree=$2; shift 2
env "$@" GGML_VK_PERF_LOGGER=1 numactl --cpunodebind=0,2 --interleave=0,2 $tree/build/bin/llama-server -m models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  -ngl 99 -cmoe -fa on -c 16384 -ctk q8_0 -ctv q8_0 -np 1 -t 12 --numa numactl -ub ${UB:-1024} -lm none --moe-cache-mib 1024 --port 8916 > logs/$name.server.log 2>&1 & S=$!
for i in $(seq 200); do curl -sf http://127.0.0.1:8916/health > /dev/null && break; kill -0 $S || exit 2; sleep 1; done
python3 - <<P
import json,urllib.request,re,collections
post=lambda path,b: json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8916'+path,data=json.dumps(b).encode(),headers={'Content-Type':'application/json'}),timeout=900))
t=post('/tokenize',dict(content=open('bench/data/long.txt').read()))['tokens']
post('/completion',dict(prompt=t[1000:5096],n_predict=1,cache_prompt=False))
n0=open('logs/$name.server.log',errors='replace').read().count('Vulkan Timings:')
r=post('/completion',dict(prompt=t[:4096],n_predict=1,cache_prompt=False)); print('prompt %.1f tok/s with the timer on'%r['timings']['prompt_per_second'])
b=open('logs/$name.server.log',errors='replace').read().split('Vulkan Timings:')[1+n0:]
agg=collections.defaultdict(lambda:[0,0.0])
for x in b:
    for l in x.splitlines():
        m=re.match(r'.*?([A-Z_a-z][^:]*): (\d+) x ([\d.]+) us = ([\d.]+) us',l)
        if m: k=re.sub(r'n=\d+','n=*',m.group(1).strip()); a=agg[k]; a[0]+=int(m.group(2)); a[1]+=float(m.group(4))
tot=sum(a[1] for a in agg.values()); print('GPU %.2f s in %d graphs'%(tot/1e6,len(b)))
for k,a in sorted(agg.items(),key=lambda x:-x[1][1])[:18]: print('  %6.2f s %5.1f%%  %5d x  %s'%(a[1]/1e6,100*a[1]/tot,a[0],k[:120]))
P
kill -INT $S; wait $S
