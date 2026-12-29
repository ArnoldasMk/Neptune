#!/usr/bin/env python3
"""Neptune quality check: greedy output of 10 fixed prompts, with the margin between the two best tokens.

  bench/quality.py save    NAME [--env K=V ...] -- <llama-server command>     writes bench/quality/NAME.json
  bench/quality.py compare REF NAME                                           compares two saved files

compare reports, for each prompt, the first token that differs and the log-probability margin of the reference there.
A tiny margin (< 0.05) means two tokens were practically tied, which floating-point rounding can flip. A large margin at
the first difference is a real change and must be investigated. Tokens after the first difference are not compared,
because the two texts have different contexts from there on.
It also compares the log-probabilities of the tokens before the difference (mean and maximum absolute change).
"""
import argparse, json, os, shlex, signal, subprocess, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench", "quality")
N = 128
PROMPTS = [
    "def merge_intervals(intervals):\n    \"\"\"Merge overlapping [start, end] intervals and return them sorted.\"\"\"\n",
    "Fix the bug in this C function and explain the fix:\n\nchar *copy(const char *s) {\n    char *d = malloc(strlen(s));\n    strcpy(d, s);\n    return d;\n}\n\nAnswer:",
    "User: What is 17 * 23 + 48 / 6? Show each step.\n\nAssistant:",
    "The capital of Australia is",
    "Translate to French: \"The meeting was moved to Thursday because the train was late.\"\nFrench:",
    "Lietuvos sostinė yra",
    "--- a/server.py\n+++ b/server.py\n@@ -10,7 +10,7 @@ def handle(request):\n     user = load_user(request.user_id)\n-    if user.is_admin = True:\n+",
    "Return only JSON with the fields name, year and authors for the paper \"Attention Is All You Need\".\n\n{",
    "Summarise in three bullet points: Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make sugar and oxygen. It takes place in the chloroplasts, mostly in the leaves.\n\n-",
    "SELECT customers.name, COUNT(orders.id) AS n_orders\nFROM customers\n",
]


def http(port, path, body=None, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def save(a):
    cmd = a.rest
    env = dict(os.environ, **dict(e.split("=", 1) for e in a.env))
    log = open(os.path.join(ROOT, "logs", f"quality-{a.name}.log"), "w")
    srv = subprocess.Popen(cmd + ["--host", "127.0.0.1", "--port", "8912"], stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                print("server exited", srv.returncode, log.name); return 2
            try:
                if http(8912, "/health", timeout=5).get("status") == "ok": break
            except Exception: pass
            if time.time() - t0 > 900: return 3
            time.sleep(1)
        res = []
        for p in PROMPTS:
            r = http(8912, "/completion", {"prompt": p, "n_predict": N, "temperature": 0, "seed": 1, "cache_prompt": False, "n_probs": 2, "return_tokens": True})
            toks = [dict(id=c["id"], lp=c["logprob"], margin=(c["top_logprobs"][0]["logprob"] - c["top_logprobs"][1]["logprob"]) if len(c.get("top_logprobs", [])) > 1 else None)
                    for c in r.get("completion_probabilities", [])]
            res.append(dict(prompt=p, text=r["content"], tokens=toks))
        os.makedirs(OUT, exist_ok=True)
        json.dump(dict(cmd=shlex.join(cmd), env=a.env, results=res), open(f"{OUT}/{a.name}.json", "w"), indent=1, ensure_ascii=False)
        print(f"saved {OUT}/{a.name}.json, tokens per prompt: {[len(x['tokens']) for x in res]}")
    finally:
        srv.send_signal(signal.SIGINT)
        try: srv.wait(60)
        except subprocess.TimeoutExpired: srv.kill()
    return 0


def compare(ref, name):
    A, B = (json.load(open(f"{OUT}/{n}.json"))["results"] for n in (ref, name))
    same = bad = 0
    for i, (x, y) in enumerate(zip(A, B)):
        tx, ty = x["tokens"], y["tokens"]
        n = next((k for k, (u, v) in enumerate(zip(tx, ty)) if u["id"] != v["id"]), min(len(tx), len(ty)))
        d = [abs(u["lp"] - v["lp"]) for u, v in zip(tx[:n], ty[:n])]
        stat = f"|dlogp| mean {sum(d)/len(d):.4f} max {max(d):.4f}" if d else ""
        if n == len(tx) == len(ty):
            same += 1; print(f"  prompt {i}: identical, {n} tokens, {stat}")
        else:
            m = tx[n]["margin"] if n < len(tx) else None
            big = m is None or m >= 0.05; bad += big
            print(f"  prompt {i}: differs at token {n}, reference margin {m if m is None else round(m, 4)} -> {'INVESTIGATE' if big else 'near tie'}, {stat}")
    print(f"{ref} vs {name}: {same}/{len(A)} identical, {len(A)-same-bad} near ties, {bad} to investigate")
    return 1 if bad else 0


argv, rest = sys.argv[1:], []
if "--" in argv:                       # everything after -- is the server command
    argv, rest = argv[:argv.index("--")], argv[argv.index("--") + 1:]
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["save", "compare"]); ap.add_argument("name"); ap.add_argument("other", nargs="?")
ap.add_argument("--env", action="append", default=[]); a = ap.parse_args(argv); a.rest = rest
sys.exit(save(a) if a.mode == "save" else compare(a.name, a.other))
