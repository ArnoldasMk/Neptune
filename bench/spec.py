#!/usr/bin/env python3
"""usage: bench/spec.py <tag> [n tokens] -- [K=V ...] <llama-server command>    Speculative decoding: speed, acceptance and same text.

Four greedy prompts (code edit, code, chat, prose) of --n tokens each. Writes bench/quality/spec-<tag>.json. If bench/quality/spec-REF.json
exists (tag REF without a draft), the first different token is shown for each prompt.
"""
import json, os, signal, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import wait_quiet, busy_ticks, proc_ticks, HZ, cool_down
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
i = sys.argv.index("--"); tag = sys.argv[1]; n = int(sys.argv[2]) if i > 2 else 192; ref = os.environ.get("REF", "none"); rest = sys.argv[i + 1:]
env = dict(os.environ)
while "=" in rest[0] and not rest[0].startswith("-"): k, v = rest.pop(0).split("=", 1); env[k] = v
code = open("bench/deep.py").read()[:6000]
P = {"edit": "Here is a Python file:\n```python\n" + code + "\n```\nRepeat the whole file, but rename the class Clocks to GpuClocks everywhere. Output only the code.\n```python\n",
     "code": open("bench/data/short_code.txt").read(), "chat": open("bench/data/short_chat.txt").read(), "prose": open("bench/data/short_prose.txt").read()}
def req(path, body=None, t=1800):
    r = urllib.request.Request("http://127.0.0.1:8911" + path, data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=t))
log = open(f"logs/server-spec-{tag}.log", "w"); s = subprocess.Popen(rest + ["--host", "127.0.0.1", "--port", "8911"], stdout=log, stderr=subprocess.STDOUT, env=env)
signal.signal(signal.SIGTERM, lambda *x: sys.exit(1)); out = {}
try:
    while True:
        try: req("/health", t=3); break
        except OSError:
            if s.poll() is not None: sys.exit("server exited, see logs/server-spec-%s.log" % tag)
            time.sleep(0.5)
    req("/completion", dict(prompt="Warm up the cache: 1 2 3", n_predict=48, temperature=0, ignore_eos=True))
    refs = json.load(open(f"bench/quality/spec-{ref}.json")) if os.path.exists(f"bench/quality/spec-{ref}.json") else {}
    for k, p in P.items():
        for attempt in range(4):
            cool_down(); wait_quiet(5.0, 90); w0, b0, p0 = time.time(), busy_ticks(), proc_ticks(s.pid)
            r = req("/completion", dict(prompt=p, n_predict=n, temperature=0, seed=1, ignore_eos=True, cache_prompt=False, return_tokens=True)); t = r["timings"]
            other = ((busy_ticks() - b0) - (proc_ticks(s.pid) - p0)) / HZ / (time.time() - w0)
            if other <= 6: break
        tok = r["tokens"]; out[k] = tok
        d = refs.get(k); diff = "" if d is None else "same text" if d[:len(tok)] == tok[:len(d)] else f"differs at token {next(j for j, (a, b) in enumerate(zip(d, tok)) if a != b)}"
        dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        print(f"  {k:6s} {t['predicted_per_second']:6.2f} tok/s  {t['predicted_per_token_ms']:6.1f} ms  accepted {da}/{dn}{f' = {100*da/dn:.0f}%' if dn else ''}  {diff}  (other cores {other:.1f})", flush=True)
finally:
    s.send_signal(signal.SIGINT)
    try: s.wait(60)
    except subprocess.TimeoutExpired: s.kill()
json.dump(out, open(f"bench/quality/spec-{tag}.json", "w"))
