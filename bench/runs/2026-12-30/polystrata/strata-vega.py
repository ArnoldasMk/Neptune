#!/usr/bin/env python3
"""usage: bench/strata.py <context> <depth,depth> <new prompt tokens> <gen> [K=V ...] [engine arguments]   PolyStrata (refs/PolyStrata-new) with the tokens of deep.py
For each depth: reads the text up to there, then twice <new> tokens more and <gen> tokens of answer. Times are taken here, from the output of the engine."""
import json, os, subprocess, sys, time, statistics
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..'); sys.path.insert(0, 'bench')
from bench import cool_down, paused
TAG = os.environ.get('TAG', 'pv')   # name of the gpurun log: the time of heat pauses is left out
ctx, depths, new, gen = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), int(sys.argv[4])
rest = sys.argv[5:]; env = dict(os.environ)
while rest and '=' in rest[0] and rest[0][0] != '-': k, v = rest.pop(0).split('=', 1); env[k] = v
tok = json.load(open('logs/deep.tokens.json'))
M = 'models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf'
cmd = ['refs/PolyStrata-new/build-vega/strata-poly', '--model', M, '--serve', '--max-context', ctx] + rest
print('cmd', ' '.join(cmd), flush=True)
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open('logs/strata-engine.log', 'w'), env=env, text=True, bufsize=1)
def line():
    l = p.stdout.readline()
    if not l: print('engine ended', p.wait()); sys.exit(1)
    return l.rstrip('\n')
t0 = time.time(); l = line()
while not l.startswith('READY'): l = line()
print('ready after %.0f s: %s' % (time.time() - t0, l[:300]), flush=True)
vram = lambda: [int(open(f).read()) // 1048576 for f in __import__('glob').glob('/sys/class/drm/card*/device/mem_info_vram_used')]
def run(ids, n):
    t = time.time(); p.stdin.write('GEN %d %s\n' % (n, ','.join(map(str, ids)))); p.stdin.flush(); at = []; out = []
    while True:
        l = line()
        if l.startswith('T '): at.append(time.time()); out.append(l.split()[1])
        elif l.startswith(('DONE', 'END', 'ERR')): return t, at, out, l
answers = []
for d in depths:
    t, at, out, l = run(tok[:d], 1); at = [at[0] - paused(TAG, t)] if at else at; print('%7d fill    %7.1f tok/s' % (d, d / (at[0] - t)) if at else l, l[:260], flush=True)
    for i in range(1, 4):
        cool_down(); t, at, out, l = run(tok[:d + i * new], gen); ps = paused(TAG, t)
        if len(at) < 2: print(l[:300]); continue
        answers.append(out)
        print('%7d prompt  %7.1f tok/s (%d new)   gen %6.2f tok/s, last half %6.2f  n=%d  vram %s paused %.0f s | %s' % (d, new / (at[0] - t), new, (len(at) - 1) / (at[-1] - at[0]), (len(at) // 2) / (at[-1] - at[-1 - len(at) // 2]), len(at), vram(), ps, l[:260]), flush=True)
p.stdin.close(); p.wait(timeout=60)
json.dump(dict(depths=depths, new=new, answers=answers), open('logs/strata-answers.json', 'w'))
