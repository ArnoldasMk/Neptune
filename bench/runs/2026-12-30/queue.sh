cd /home/armol/projektai/Neptune
rm -f logs/ps-120k.log; bench/gpurun.sh 4200 ps-120k numactl --cpunodebind=0,2 --interleave=0,2 python3 bench/strata.py 131072 120000 2048 96 STRATA_NEMO_ROUTE_GPU=1 --kv q8_0 --kv-whole --threads 24 --any-node --vram-reserve-mib 256 --no-draft --lookup 0 --window 1 > /dev/null 2>&1; echo PSDONE
cat > /tmp/cmp.py <<'P'
import json,time,urllib.request
def req(p,b=None,t=900):
    r=urllib.request.Request('http://127.0.0.1:8911'+p,data=json.dumps(b).encode() if b else None,headers={'Content-Type':'application/json'}); return json.load(urllib.request.urlopen(r,timeout=t))
while True:
    try: req('/health'); break
    except OSError: time.sleep(.5)
tok=json.load(open('logs/deep.tokens.json')); a=json.load(open('logs/strata-answers.json')); req('/slots/0?action=restore',dict(filename='next-120k')); d=a['depths'][0]
for i,s in enumerate(a['answers'],1):
    r=req('/completion',dict(prompt=tok[:d+i*a['new']],n_predict=len(s),temperature=0,seed=1,cache_prompt=True,ignore_eos=True,return_tokens=True)); s=[int(x) for x in s]; o=r['tokens']
    n=next((j for j,(x,y) in enumerate(zip(s,o)) if x!=y),None); t=r['timings']
    print('answer %d: PolyStrata and ours %s | ours: prompt %.1f gen %.1f'%(i,'same' if n is None else 'differ at token %d of %d'%(n,len(s)),t['prompt_per_second'],t['predicted_per_second']))
    print('   P:',repr(req('/detokenize',dict(tokens=s))['content'][:160])); print('   O:',repr(r['content'][:160]))
P
cat > /tmp/cmp.sh <<'S'
env LLAMA_MOE_CACHE_FUSED=1 LLAMA_MOE_CACHE_NODE_SPLIT=0.42 GGML_VK_HOST_CALL_EVENTS=2 GGML_ALLOC_KEEP_CHUNKS=1 LLAMA_MOE_CACHE_STREAM=256 LLAMA_NEMOCHONK_ATTN_CHUNK=512 numactl --cpunodebind=0,2 --interleave=0,2 wt/bin-serve/build/bin/llama-server -m models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -cmoe -fa on -c 131072 -ctk q8_0 -ctv q8_0 -np 1 -t 12 --numa numactl -lm none -ub 2048 --moe-cache-mib 1634 --moe-cache-cpu-share 0.85 --slot-save-path models-local/slots/ --host 127.0.0.1 --port 8911 > logs/server-cmp.log 2>&1 & S=$!
python3 /tmp/cmp.py; kill -INT $S; wait $S
S
rm -f logs/cmp.log; bench/gpurun.sh 300 cmp bash /tmp/cmp.sh > /dev/null 2>&1; grep -v '^###' logs/cmp.log
UB=1024 MIB=1000 bench/needle.sh stock . 2>&1 | tail -4
UB=2048 bench/needle.sh final wt/bin-serve 2>&1 | tail -4
for r in stock f16; do python3 bench/needle.py compare $r final; done; python3 bench/needle.py compare f16 stock; date; echo QUEUEDONE
