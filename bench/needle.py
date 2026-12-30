#!/usr/bin/env python3
"""Quality with a full context: facts at 12 depths, and the probabilities of the next tokens.

  bench/needle.py run NAME [--tokens 120000] -- [K=V ...] <llama-server command>     writes bench/quality/needle-NAME.json
  bench/needle.py compare REF NAME

Facts: "The access code of the <animal> depot is <number>." Asked in both directions, greedy, the answer must start with the right word.
Probabilities: the text goes on for --steps tokens. At each one the 200 best tokens with their log-probabilities are kept.
compare gives the KL divergence of NAME from REF over these tokens, and how often the best token is the same.
"""
import json, math, os, random, signal, subprocess, sys, time, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); PORT = 8911
OUT = lambda n: f"bench/quality/needle-{n}.json"
ANIMALS = "Falcon Otter Badger Heron Lynx Walrus Gecko Magpie Bison Ferret Pelican Marmot".split(); DEPTHS = [.02, .1, .2, .3, .4, .5, .6, .7, .8, .88, .94, .98]

def req(path, body=None, t=7200):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=t))

def run(name, args):
    n = 120000; steps = 64
    while args[0] != "--":
        k = args.pop(0); v = args.pop(0)
        if k == "--tokens": n = int(v)
        if k == "--steps": steps = int(v)
    args.pop(0); env = dict(os.environ)
    while "=" in args[0] and not args[0].startswith("-"): k, v = args.pop(0).split("=", 1); env[k] = v
    log = open(f"logs/server-needle-{name}.log", "w"); signal.signal(signal.SIGTERM, lambda *x: sys.exit(1))
    s = subprocess.Popen(args + ["--host", "127.0.0.1", "--port", str(PORT), "--slot-save-path", "models-local/slots/"], stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        while True:
            try: req("/health", t=3); break
            except OSError:
                if s.poll() is not None: sys.exit("server exited")
                time.sleep(0.5)
        tok = lambda t: req("/tokenize", dict(content=t))["tokens"]
        text = tok(open("bench/data/deep.txt").read()); rng = random.Random(5); codes = [str(rng.randrange(1000, 9999)) for _ in ANIMALS]
        base, last = [], 0
        for a, c, d in zip(ANIMALS, codes, DEPTHS):
            p = int(n * d); base += text[last:p] + tok(f"\n\nThe access code of the {a} depot is {c}.\n\n"); last = p
        cont = text[n:n + steps]; base += text[last:n]
        ask = lambda toks, k, **kw: req("/completion", dict(prompt=toks, n_predict=k, temperature=0, seed=1, cache_prompt=True, **kw))
        t0 = time.time(); r = ask(base, 1); print(f"{name}: read {len(base)} tokens in {time.time()-t0:.0f} s, {r['timings']['prompt_per_second']:.0f} tok/s", flush=True)
        res = dict(name=name, n=len(base), facts=[], probs=[])
        for a, c, d in zip(ANIMALS, codes, DEPTHS):
            f = ask(base + tok(f"\n\nQuestion: What is the access code of the {a} depot?\nAnswer: The access code of the {a} depot is"), 8)["content"]
            b = ask(base + tok(f"\n\nQuestion: Which depot has the access code {c}?\nAnswer: The access code {c} belongs to the"), 6)["content"]
            ok = f.strip().startswith(c), b.strip().lower().startswith(a.lower()); res["facts"].append([d, a, c, f, b, *ok])
            print(f"  depth {100*d:3.0f}%  {a:8s} {c}: {'OK  ' if ok[0] else 'MISS'} {f.strip()[:12]!r:16s} reverse {'OK  ' if ok[1] else 'MISS'} {b.strip()[:16]!r}", flush=True)
        # last, because each request leaves a context checkpoint
        for i in range(steps):
            q = ask(base + cont[:i], 1, n_probs=200)["completion_probabilities"][0]["top_logprobs"]; res["probs"].append({str(x["id"]): x["logprob"] for x in q})
        json.dump(res, open(OUT(name), "w")); print(f"  facts {sum(x[5] for x in res['facts'])}/12, reverse {sum(x[6] for x in res['facts'])}/12")
    finally:
        s.send_signal(signal.SIGINT)
        try: s.wait(90)
        except subprocess.TimeoutExpired: s.kill()

def compare(a, b):
    A, B = json.load(open(OUT(a)))["probs"], json.load(open(OUT(b)))["probs"]; kl, same = [], 0
    for p, q in zip(A, B):
        ks = [k for k in p if k in q]; kl.append(sum(math.exp(p[k]) * (p[k] - q[k]) for k in ks)); same += max(p, key=p.get) == max(q, key=q.get)
    m = sum(kl) / len(kl); sd = (sum((x - m) ** 2 for x in kl) / (len(kl) - 1) / len(kl)) ** .5
    print(f"{b} against {a}: KL {m:.5f} +/- {sd:.5f}, largest {max(kl):.4f}, same best token {same}/{len(kl)}")

if sys.argv[1] == "run": run(sys.argv[2], sys.argv[3:])
else: compare(sys.argv[2], sys.argv[3])
