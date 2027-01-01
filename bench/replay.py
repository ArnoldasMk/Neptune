#!/usr/bin/env python3
"""usage: bench/gpurun.sh 1500 TAG python3 bench/replay.py TAG CAP TREE [K=V ...] [-- server args]

Replays a recorded session of a coding agent (bench/data/agent-steps.json, 20 requests of pi without extensions) with bench/serve.sh and the build in TREE.
The context only grows, so each build does the same work. Each request appends as many tokens as the server read in the recording (the same text), then writes at most CAP tokens. Greedy, with the n-gram drafts of serve.sh.
Time in pauses of gpurun.sh is taken out."""
import json,os,re,signal,subprocess,sys,time,urllib.request
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); tag,cap,tree=sys.argv[1],int(sys.argv[2]),sys.argv[3]; rest=sys.argv[4:]; i=rest.index('--') if '--' in rest else len(rest)
env=dict(os.environ,NEPTUNE_TREE=os.path.abspath(tree),NEPTUNE_CACHE=os.path.abspath('logs/cache-replay'),**dict(x.split('=',1) for x in rest[:i])); subprocess.run(['rm','-rf','logs/cache-replay'])
P=8912
def req(p,b=None,t=3600): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{P}{p}',data=json.dumps(b).encode() if b is not None else None,headers={'Content-Type':'application/json'}),timeout=t))
signal.signal(signal.SIGTERM,lambda *a:sys.exit(1))
srv=subprocess.Popen(['bench/serve.sh','--port',str(P),'--cache-disk-max-size','2048',*rest[i+1:]],stdout=open(f'logs/server-{tag}.log','w'),stderr=subprocess.STDOUT,env=env)
def busy(): v=list(map(int,open('/proc/stat').readline().split()[1:9])); return sum(v)-v[3]-v[4]
def mine(): f=open(f'/proc/{srv.pid}/stat').read().rsplit(')',1)[1].split(); return int(f[11])+int(f[12])
try:
    while True:
        try: req('/health',t=3); break
        except OSError:
            if srv.poll() is not None: sys.exit('server exited')
            time.sleep(.5)
    f='bench/data/agent-steps.json'
    S=json.load(open(f)); ctx=[]; R=[]; w0,b0,p0=time.time(),busy(),mine()
    for new,n in S:
        ctx=ctx+new; t0=time.time(); r=req('/completion',dict(prompt=ctx,n_predict=min(n,cap),temperature=0,seed=1,cache_prompt=True,ignore_eos=True,return_tokens=True,id_slot=0)); t1=time.time(); ctx=ctx+r['tokens']; t=r['timings']
        R.append(dict(new=t['prompt_n'],wrote=t['predicted_n'],dn=t.get('draft_n',0),da=t.get('draft_n_accepted',0),read_ms=t['prompt_ms'],write_ms=t['predicted_ms'],t0=t0,t1=t1,want=len(new)))
    w=time.time()-w0; other=((busy()-b0)-(mine()-p0))/100/w
    p=[];q=[]
    for l in open(f'logs/{tag}.temps') if os.path.exists(f'logs/{tag}.temps') else []:
        if l.startswith('PAUSED'): p.append(int(l.split()[1]))
        if l.startswith('RESUMED'): q.append(int(l.split()[1]))
    pause=sum(max(0,min(b,R[-1]['t1'])-max(a,R[0]['t0'])) for a,b in zip(p,q))
    rd,wr=sum(x['read_ms'] for x in R)/1e3,sum(x['write_ms'] for x in R)/1e3
    print(f"{tag}: total {rd+wr:.1f} s | read {sum(x['new'] for x in R)} tokens {rd:.1f} s | wrote {sum(x['wrote'] for x in R)} in {wr:.1f} s = {sum(x['wrote'] for x in R)/wr:.2f} tok/s | drafts {sum(x['da'] for x in R)}/{sum(x['dn'] for x in R)} | context {len(ctx)} | pauses {pause:.0f} s | other cores {other:.1f}",flush=True)
    if any(x['new']>x['want']+8 for x in R): print('  more read than appended:',[(x['want'],x['new']) for x in R if x['new']>x['want']+8])
    json.dump(R,open(f'logs/{tag}.json','w'))
finally:
    srv.send_signal(signal.SIGINT)
    try: srv.wait(60)
    except subprocess.TimeoutExpired: srv.kill()
