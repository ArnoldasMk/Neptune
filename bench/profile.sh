#!/bin/bash
# usage: bench/profile.sh <name> <tree> [K=V ...] -- [server args]     perf profile of 200 generated tokens (short code prompt)
# Writes logs/<name>.perf.data and prints the time per thread group and the top symbols.
cd "$(dirname "$0")/.." || exit 1
name=$1 tree=$2; shift 2; envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
PRE=${PRE-numactl --physcpubind=0-15,32-47 --interleave=0,2}
env "${envs[@]}" $PRE $tree/build/bin/llama-server -m $M -ngl 99 -cmoe -fa on -c 32768 -ctk q8_0 -ctv q8_0 -np 1 -t ${T:-16} --numa numactl -ub ${UB:-256} --port 8914 "$@" > logs/$name.server.log 2>&1 &
S=$!; trap 'kill -INT $S 2>/dev/null; wait $S 2>/dev/null' EXIT
for i in $(seq 200); do curl -sf http://127.0.0.1:8914/health >/dev/null && break; kill -0 $S || exit 2; sleep 1; done
python3 - <<P
import json,urllib.request,subprocess,threading,time
def ask(p,n):
    r=urllib.request.Request('http://127.0.0.1:8914/completion',data=json.dumps(dict(prompt=p,n_predict=n,temperature=0,seed=1,cache_prompt=True,ignore_eos=True)).encode(),headers={'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(r,timeout=900))
p=open('bench/data/short_code.txt').read(); ask(p,64)
import os
pid=int(subprocess.run(['pgrep','-P',str($S)],capture_output=True,text=True).stdout.split()[0]) if open('/proc/$S/comm').read().strip()!='llama-server' else $S
perf=subprocess.Popen(['perf','record','-q','-F','499','-g','--call-graph','fp','-o','logs/$name.perf.data','-p',str(pid)]) if '${NOPERF:-}'=='' else None
time.sleep(0.3); t=ask(p,200)['timings']
if perf: perf.send_signal(2); perf.wait()
print('gen %.2f tok/s, %.1f ms per token'%(t['predicted_per_second'],t['predicted_per_token_ms']))
P
