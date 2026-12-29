#!/usr/bin/env python3
"""Expert cache hit rates for recorded routing traces (bench/trace.sh), for several policies and sizes.

One pool of slots is shared by all layers, as in llama.cpp. The first 64 tokens of each trace warm the cache and are not counted.
  LRU       least recently used
  LFU       most used so far, ties by recency
  llama.cpp the CRF policy of src/llama-moe-cache.cpp, replayed by scripts/moe-cache-tune.py
  fixed     a fixed set: the experts used most in the OTHER three traces, never changed
  best      Belady: evicts the expert whose next use is farthest away. No real policy can beat it.
"""
import collections, heapq, importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("tune", f"{ROOT}/scripts/moe-cache-tune.py"); tune = importlib.util.module_from_spec(spec); sys.modules["tune"] = tune; spec.loader.exec_module(tune)
NAMES = ["code", "chat", "prose", "longdoc"]; WARM = 64
traces = {n: tune.read_trace(f"{ROOT}/bench/raw/trace-{n}.bin") for n in NAMES}
mib = traces["code"][2][0].expert_bytes / 2**20

def tokens(tr):
    """list of tokens, each a list of (layer, expert) in layer order; only single-token records (generation)"""
    first = min(il for il, _, _ in tr[3]); out = []
    for il, n_used, ids in tr[3]:
        if len(ids) != n_used: continue
        if il == first: out.append([])
        if out: out[-1].append([(il, e) for e in ids])
    return out
T = {n: tokens(t) for n, t in traces.items()}

def sim(tok, slots, policy, fixed=None):
    cache, last, freq, t, hit, tot = set(), {}, collections.Counter(), 0, 0, 0
    if policy == "best":
        nxt = collections.defaultdict(list); k = 0
        for x in tok:
            for layer in x:
                k += 1
                for e in layer: nxt[e].append(k)
        pos = collections.Counter()
    for i, x in enumerate(tok):
        for layer in x:
            t += 1
            miss = [e for e in layer if e not in cache]
            if i >= WARM: hit += len(layer) - len(miss); tot += len(layer)
            for e in layer:
                last[e] = t; freq[e] += 1
                if policy == "best": pos[e] += 1
            if fixed is not None: continue
            for e in miss:
                if len(cache) >= slots:
                    cand = [c for c in cache if c not in layer]
                    if policy == "LRU": v = min(cand, key=last.__getitem__)
                    elif policy == "LFU": v = min(cand, key=lambda c: (freq[c], last[c]))
                    else:
                        far = lambda c: nxt[c][pos[c]] if pos[c] < len(nxt[c]) else 1 << 60
                        v = max(cand, key=far)
                        if far(e) >= far(v): continue      # do not cache an expert that is needed later than all others
                    cache.discard(v)
                cache.add(e)
    return hit / tot if tot else 0

def sim_fixed(tok, keep):
    hit = tot = 0
    for x in tok[WARM:]:
        for layer in x:
            hit += sum(e in keep for e in layer); tot += len(layer)
    return hit / tot

print(f"one expert: {mib:.2f} MiB; tokens per trace: {', '.join(f'{n} {len(t)}' for n, t in T.items())}")
uniq = {n: len({e for x in t for l in x for e in l}) for n, t in T.items()}
print("different experts used, of 14336:", uniq)
rep = {n: sum(len(set(a) & set(b)) for x, y in zip(t, t[1:]) for a, b in zip(x, y)) / sum(len(l) for x in t[1:] for l in x) for n, t in T.items()}
print("share of experts also used by the token before:", {n: round(v, 3) for n, v in rep.items()})
print(f"\n{'cache GiB':>9} {'slots':>6} | " + " | ".join(f"{p:>9}" for p in ("LRU", "LFU", "llama.cpp", "fixed", "best")) + "   (mean of 4 traces)")
for gib in (1.0, 1.5, 2.0, 2.4, 3.0, 4.0, 6.0):
    slots = int(gib * 1024 / mib); r = collections.defaultdict(list)
    for n in NAMES:
        for p in ("LRU", "LFU", "best"): r[p].append(sim(T[n], slots, p))
        try:
            up, cpu = tune.replay(traces[n], gib * 1024, 0.0, WARM); r["llama.cpp"].append(1 - (up + cpu) * 1024 / (len(traces[n][2][0].layers) * traces[n][1] * mib))
        except Exception as e: r["llama.cpp"].append(float("nan"))
        cnt = collections.Counter(e for m in NAMES if m != n for x in T[m] for l in x for e in l)
        r["fixed"].append(sim_fixed(T[n], {e for e, _ in cnt.most_common(slots)}))
    f = lambda v: f"{sum(v)/len(v)*100:8.1f}%" if all(isinstance(x, float) for x in v) else str(v[0])[:9]
    print(f"{gib:9.1f} {slots:6d} | " + " | ".join(f(r[p]) for p in ("LRU", "LFU", "llama.cpp", "fixed", "best")), flush=True)
