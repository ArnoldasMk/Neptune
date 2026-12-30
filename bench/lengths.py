#!/usr/bin/env python3
"""usage: bench/lengths.py -- [K=V ...] <llama-server command>    Prompts of many lengths, each with a different last ubatch, then a few tokens. Finds crashes, prints the text hashes."""
import hashlib, json, os, random, signal, subprocess, sys, time, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); args = sys.argv[2:]; env = dict(os.environ)
while "=" in args[0] and not args[0].startswith("-"): k, v = args.pop(0).split("=", 1); env[k] = v
def req(path, body=None, t=1800):
    r = urllib.request.Request("http://127.0.0.1:8911" + path, data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=t))
log = open("logs/server-lengths.log", "w"); s = subprocess.Popen(args + ["--host", "127.0.0.1", "--port", "8911", "--slot-save-path", "models-local/slots/"], stdout=log, stderr=subprocess.STDOUT, env=env); signal.signal(signal.SIGTERM, lambda *x: sys.exit(1))
try:
    while True:
        try: req("/health", t=3); break
        except OSError:
            if s.poll() is not None: sys.exit("server exited")
            time.sleep(0.5)
    tok = req("/tokenize", dict(content=open("bench/data/deep.txt").read()))["tokens"]; h = []
    base = int(os.environ.get("BASE", 9300))
    if os.environ.get("SLOT"): req("/slots/0?action=restore", dict(filename=os.environ["SLOT"]))
    req("/completion", dict(prompt=tok[:base], n_predict=1, temperature=0, cache_prompt=True))
    for n in [1, 3, 9, 20, 33, 60, 100, 200, 260, 400, 511, 513, 600, 1000, 1023, 1025, 1100, 1300, 1537, 2047, 2049, 2100, 2500]:
        r = req("/completion", dict(prompt=tok[:base] + tok[20000 + n:20000 + 2 * n], n_predict=12, temperature=0, seed=1, cache_prompt=True, ignore_eos=True)); t = r["timings"]
        h.append(hashlib.sha1(r["content"].encode()).hexdigest()[:4]); print(f"{n}:{t['prompt_n']}:{h[-1]}", end=" ", flush=True)
    print("\nall lengths done")
finally:
    s.send_signal(signal.SIGINT)
    try: s.wait(60)
    except subprocess.TimeoutExpired: s.kill()
