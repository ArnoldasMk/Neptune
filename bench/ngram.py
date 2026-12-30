#!/usr/bin/env python3
"""usage: bench/ngram.py    N-gram drafts on and off with 120,000 tokens in the context: a code edit and a text, twice each.
Starts bench/serve.sh on port 8911 with and without --no-ngram. Needs models-local/slots/next-120k. Run it through bench/gpurun.sh."""
import json, os, signal, subprocess, sys, time, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
cache = os.path.join(ROOT, "logs", "ngram-cache"); os.makedirs(cache + "/slots", exist_ok=True)
if not os.path.exists(cache + "/slots/next-120k"): os.symlink(ROOT + "/models-local/slots/next-120k", cache + "/slots/next-120k")
signal.signal(signal.SIGTERM, lambda *x: sys.exit(1))
def req(path, body=None, t=900):
    r = urllib.request.Request("http://127.0.0.1:8911" + path, data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=t))
code = open("bench/deep.py").read()[:6000]
ask = "\n\nHere is a Python file:\n```python\n" + code + "\n```\nRepeat the whole file, but rename the class Clocks to GpuClocks everywhere. Output only the code.\n```python\n"
for args in (["--no-ngram"], []):
    print("==", "bench/serve.sh", *args, flush=True); t0 = time.time()
    s = subprocess.Popen(["bench/serve.sh", *args, "--port", "8911"], stdout=open("logs/server-ngram.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, NEPTUNE_CACHE=cache))
    try:
        while True:
            try: req("/health", t=3); break
            except OSError:
                if s.poll() is not None: sys.exit("server exited, see logs/server-ngram.log")
                time.sleep(0.5)
        print(f"ready after {time.time() - t0:.0f} s", flush=True)
        tok = req("/tokenize", dict(content=open("bench/data/deep.txt").read()))["tokens"]; e = req("/tokenize", dict(content=ask))["tokens"]; req("/slots/0?action=restore", dict(filename="next-120k"))
        req("/completion", dict(prompt=tok[:120004], n_predict=96, temperature=0, ignore_eos=True, cache_prompt=True))   # warms up the expert cache
        for name, p in (("edit", tok[:120000] + e), ("text", tok[:122000])) * 2:
            t = req("/completion", dict(prompt=p, n_predict=192, temperature=0, seed=1, ignore_eos=True, cache_prompt=True))["timings"]
            print(f"{name} at {len(p)} tokens: {t['predicted_per_second']:.1f} tok/s, drafts {t.get('draft_n_accepted', 0)} of {t.get('draft_n', 0)} accepted", flush=True)
    finally:
        s.send_signal(signal.SIGINT)
        try: s.wait(60)
        except subprocess.TimeoutExpired: s.kill()
