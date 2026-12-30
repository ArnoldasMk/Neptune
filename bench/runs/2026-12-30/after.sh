#!/bin/bash
# usage: bench/after.sh <tag> <tree> [K=V ...]     generation right after a prompt: first run, second run, 2048 new tokens, then two more runs
cd "$(dirname "$0")/.." || exit 1
n=$1 t=$2; shift 2; rm -f logs/$n.log; cat > /tmp/after.py <<'P'
import json,sys,time,urllib.request
def req(p,b=None,t=900):
    r=urllib.request.Request('http://127.0.0.1:8911'+p,data=json.dumps(b).encode() if b else None,headers={'Content-Type':'application/json'}); return json.load(urllib.request.urlopen(r,timeout=t))
while True:
    try: req('/health'); break
    except OSError: time.sleep(.5)
tok=req('/tokenize',dict(content=open('bench/data/deep.txt').read()))['tokens']; req('/slots/0?action=restore',dict(filename='next-120k'))
g=lambda p: req('/completion',dict(prompt=p,n_predict=96,temperature=0,seed=1,cache_prompt=True,ignore_eos=True))
out=[]
for p in (tok[:120004],tok[:120011],tok[:122100],tok[:122107],tok[:124200]):
    r=g(p)['timings']; out.append('%d new: %.1f'%(r['prompt_n'],r['predicted_per_second']))
print('  '.join(out))
P
cat > /tmp/after_$n.sh <<S
env LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=2 GGML_ALLOC_KEEP_CHUNKS=1 LLAMA_MOE_CACHE_STREAM=256 LLAMA_NEMOCHONK_ATTN_CHUNK=512 $* numactl --cpunodebind=0,2 --interleave=0,2 $t/build/bin/llama-server -m models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -cmoe -fa on -c 131072 -ctk q8_0 -ctv q8_0 -np 1 -t 12 --numa numactl -lm none -ub 2048 --moe-cache-mib 1634 --moe-cache-cpu-share 0.85 --slot-save-path models-local/slots/ --host 127.0.0.1 --port 8911 > logs/server-$n.log 2>&1 & S=\$!
python3 /tmp/after.py; kill -INT \$S; wait \$S
S
bench/gpurun.sh 300 $n bash /tmp/after_$n.sh; echo "$n: $(grep new logs/$n.log)"
