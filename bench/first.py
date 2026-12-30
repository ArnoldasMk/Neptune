#!/usr/bin/env python3
"""usage: [WARM=1] [STACKS=1] [PROMPT=1] bench/first.py [K=V ...]    Why is the first answer slow? Time and clock of every token, with 120,000 tokens in the context.
Starts wt/bin-serve, loads next-120k, generates 192 tokens three times: the first text, another text, the first text again. Run it through bench/gpurun.sh.
WARM=1 sends a dummy request before the context is loaded. STACKS=1 writes the call stacks of the first 3 s to logs/first.stacks. PROMPT=1 then reads 8,000 tokens and shows the clocks."""
import json, os, signal, subprocess, sys, threading, time, urllib.request, glob, statistics as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, "bench")
from bench import CARD
env = dict(os.environ, LLAMA_MOE_CACHE_FUSED="1", LLAMA_MOE_CACHE_NODE_SPLIT="0.42", GGML_VK_HOST_CALL_EVENTS="2", GGML_ALLOC_KEEP_CHUNKS="1", LLAMA_MOE_CACHE_STREAM="256", LLAMA_NEMOCHONK_ATTN_CHUNK="512")
env.update(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
cmd = "numactl --cpunodebind=0,2 --interleave=0,2 wt/bin-serve/build/bin/llama-server -m models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -cmoe -fa on -c 131072 -ctk q8_0 -ctv q8_0 -np 1 -t 12 --numa numactl -lm none -ub 2048 --moe-cache-mib 1634 --moe-cache-cpu-share 0.85 --slot-save-path models-local/slots/ --host 127.0.0.1 --port 8911".split()
F = [(glob.glob(CARD + "/hwmon/hwmon*/" + f) or glob.glob(CARD + "/hwmon/hwmon*/power1_*put"))[0] for f in ("freq1_input", "freq2_input", "power1_average", "temp2_input")]   # power1_input on this kernel
s = subprocess.Popen(cmd, stdout=open("logs/server-first.log", "w"), stderr=subprocess.STDOUT, env=env, preexec_fn=lambda: __import__("ctypes").CDLL(None).prctl(0x59616d61, __import__("ctypes").c_ulong(-1 & (2**64 - 1)), 0, 0, 0))   # PR_SET_PTRACER: eu-stack may read the stacks; signal.signal(signal.SIGTERM, lambda *x: sys.exit(1))
def req(path, body=None, t=900): return urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8911" + path, data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"}), timeout=t)
S = []; on = True
def sample():
    while on:
        try: S.append((time.time(), *[int(open(f).read()) / 1e6 for f in F]))
        except (OSError, ValueError): pass
        time.sleep(0.01)
def stacks():
    """thread times every 50 ms and call stacks of the busiest threads for 3 s"""
    out = open("logs/first.stacks", "w"); last = {}; t0 = time.time()
    while time.time() - t0 < 3:
        rows = []
        for t in os.listdir(f"/proc/{s.pid}/task"):
            try: f = open(f"/proc/{s.pid}/task/{t}/stat").read(); c = f[f.index("(") + 1:f.rindex(")")]; g = f.rsplit(")", 1)[1].split(); w = open(f"/proc/{s.pid}/task/{t}/wchan").read()
            except OSError: continue
            u, k = int(g[11]), int(g[12]); a, b = last.get(t, (u, k)); last[t] = (u, k)
            if u - a + k - b > 0 or t == str(s.pid): rows.append((u - a + k - b, t, c, g[0], u - a, k - b, w))
        rows.sort(reverse=True); out.write(f"== {time.time():.3f} " + " | ".join(f"{c}/{t} {st_} user {u} kernel {k} {w}" for _, t, c, st_, u, k, w in rows[:4]) + f" | {len(rows)} busy\n")
        r = subprocess.run(["eu-stack", "-1", "-p", str(s.pid)], capture_output=True, text=True); out.write("\n".join(l[:150] for l in (r.stdout + r.stderr).split("\n")[:16]) + "\n"); out.flush(); time.sleep(0.03)
def faults():
    f = open(f"/proc/{s.pid}/stat").read().rsplit(")", 1)[1].split(); return int(f[7]), int(f[9])
try:
    while True:
        try: req("/health", t=3); break
        except OSError:
            if s.poll() is not None: sys.exit("server exited")
            time.sleep(0.5)
    tok = json.load(req("/tokenize", dict(content=open("bench/data/deep.txt").read())))["tokens"]; 
    if os.environ.get("WARM"): t0 = time.time(); r = json.load(req("/completion", dict(prompt="Hello, this is a test. " * 4, n_predict=int(os.environ["WARM"]), temperature=0, ignore_eos=True, cache_prompt=False))); print(f"dummy request: {time.time() - t0:.1f} s")
    req("/slots/0?action=restore", dict(filename="next-120k")).read(); threading.Thread(target=sample, daemon=True).start()
    for name, n in (("first", 120004), ("other", 120011), ("first again", 120004)):
        if name == "first" and os.environ.get("STACKS"): threading.Thread(target=stacks, daemon=True).start()
        f0 = faults(); T = []; r = req("/completion", dict(prompt=tok[:n], n_predict=192, temperature=0, seed=1, ignore_eos=True, cache_prompt=True, stream=True))
        for l in r:
            if l.startswith(b"data:") and b'"content"' in l: T.append(time.time())
        if name == "first": print("times of the first tokens:", " ".join(f"{x:.3f}" for x in T[:4]))
        f1 = faults(); d = [1000 * (b - a) for a, b in zip(T, T[1:])]; clk = [x for x in S if T[0] <= x[0] <= T[-1]]
        print(f"{name}: {1000 / st.mean(d):.1f} tok/s, page faults {f1[0] - f0[0]} minor {f1[1] - f0[1]} major, slowest: " + ", ".join(f"token {i + 2} {d[i]:.0f} ms" for i in sorted(range(len(d)), key=lambda i: -d[i])[:3]), flush=True)
        for a, b in ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 96), (96, 128), (128, 160), (160, 191)):
            c = [x for x in clk if T[a] <= x[0] <= T[b]]; print(f"  token {a + 1:3d}-{b:3d}: median {st.median(d[a:b]):6.1f} ms  max {max(d[a:b]):6.1f}   core {st.mean(x[1] for x in c):5.0f} MHz  memory {st.mean(x[2] for x in c):4.0f} MHz  {st.mean(x[3] for x in c):4.0f} W  junction {max(x[4] for x in c) * 1000:.0f} C", flush=True)
    if os.environ.get("PROMPT"):
        time.sleep(3); t0 = time.time(); r = json.load(req("/completion", dict(prompt=tok[:128000], n_predict=1, temperature=0, cache_prompt=True))); c = [x for x in S if t0 + 1 <= x[0] <= time.time() - 0.5]
        print(f"prompt of {r['timings']['prompt_n']} tokens: {r['timings']['prompt_per_second']:.1f} tok/s, {st.mean(x[3] for x in c):.0f} W, junction {max(x[4] for x in c) * 1000:.0f} C")
        for i, n in ((1, "core"), (2, "memory")):
            h = {}
            for x in c: k = round(x[i] / 100) * 100; h[k] = h.get(k, 0) + 1
            print(f"  {n} MHz: " + "  ".join(f"{k}: {100 * v / len(c):.0f}%" for k, v in sorted(h.items())))
        q = [x for x in c if x[2] < 600]; f = [x for x in c if x[2] >= 600]; print("  power while memory is slow / fast:", *(f"{st.mean(x[3] for x in v):.0f} W" if v else "-" for v in (q, f)), " core:", *(f"{st.mean(x[1] for x in v):.0f} MHz" if v else "-" for v in (q, f)))
finally:
    on = False; s.send_signal(signal.SIGINT)
    try: s.wait(60)
    except subprocess.TimeoutExpired: s.kill()
