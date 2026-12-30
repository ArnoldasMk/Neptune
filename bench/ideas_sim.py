#!/usr/bin/env python3
"""Cache policies and expert overlap on the recorded routing traces (bench/trace.sh), for the suggestions of 30 December.

usage: bench/ideas_sim.py [slots]     default 501, one pool for all 28 layers, as in serve.sh
Per token: hits of the 280 expert uses, experts copied into the cache, experts left to the CPU. The first 64 tokens are not counted.
  now      the policy of src/llama-moe-cache.cpp with --moe-cache-cpu-share 0.85, replayed by scripts/moe-cache-tune.py
  2hit-W   a miss enters the cache only if the expert was used in the last W tokens before, the victim is the least recently used
  s3fifo   10% probation queue, 90% main queue, ghost list
  tinylfu  LRU, a miss replaces the victim only if it was used more often (counts halved every 1024 tokens)
  quota    the policy "2hit-32" with the same number of slots for each layer
  best     Belady with bypass: knows the future, no real policy can beat it
"""
import collections, importlib.util, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("tune", f"{ROOT}/scripts/moe-cache-tune.py"); tune = importlib.util.module_from_spec(spec); sys.modules["tune"] = tune; spec.loader.exec_module(tune)
NAMES = ["code", "chat", "prose", "longdoc"]; WARM = 64; SLOTS = int(sys.argv[1]) if len(sys.argv) > 1 else 501

def tokens(tr):
    first = min(il for il, _, _ in tr[3]); out = []
    for il, n_used, ids in tr[3]:
        if len(ids) != n_used: continue
        if il == first: out.append([])
        if out: out[-1].append([(il, e) for e in ids])
    return [t for t in out if len(t) == 28]
T = {n: tokens(tune.read_trace(f"{ROOT}/bench/raw/trace-{n}.bin")) for n in NAMES}

def now(tok, slots, share=0.85, warm=WARM):
    lru = tune.ClassLRU(sorted({l[0][0] for l in tok[0]}), 512, slots); acc = collections.Counter(); h = f = c = 0; per = []
    for i, t in enumerate(tok):
        th = 0
        for layer in t:
            il = layer[0][0]
            def n_cpu(n_miss):
                v = n_miss*(round(share*65536) if lru.n_filled == lru.n_slots else 0) + acc[il]; acc[il] = v & 0xFFFF; return v >> 16
            fill, cpu = lru.plan(il, [e for _, e in layer], 10, 10, n_cpu); hit = len(layer) - fill - cpu; th += hit
            if i >= warm: h += hit; f += fill; c += cpu
        per.append(th)
    n = len(tok) - warm; return h/n, f/n, c/n, per

def generic(tok, slots, admit, victim_rank, quota=False):
    cache = {}; last = {}; hist = collections.defaultdict(collections.deque); freq = collections.Counter(); h = f = c = 0; clock = 0
    per_layer = collections.Counter(); lim = slots//28
    for i, t in enumerate(tok):
        if i and i % 1024 == 0:
            for k in freq: freq[k] //= 2
        for layer in t:
            clock += 1; sel = set(layer); miss = [e for e in layer if e not in cache]
            if i >= WARM: h += len(layer) - len(miss)
            for e in layer:
                freq[e] += 1
                if e in cache: cache[e] = clock
            for e in miss:
                il = e[0]; full = per_layer[il] >= lim if quota else len(cache) >= slots
                ok = True
                if full:
                    cand = [k for k in cache if k not in sel and (not quota or k[0] == il)]
                    v = min(cand, key=lambda k: victim_rank(cache, freq, k)) if cand else None
                    ok = v is not None and admit(last, freq, e, i, v)
                    if ok: del cache[v]; per_layer[v[0]] -= 1
                if ok: cache[e] = clock; per_layer[il] += 1
                if i >= WARM: f += ok; c += not ok
            for e in layer: last[e] = i
    n = len(tok) - WARM; return h/n, f/n, c/n

lru_rank = lambda cache, freq, k: cache[k]
def two_hit(w): return lambda last, freq, e, i, v: e in last and i - last[e] <= w

def s3fifo(tok, slots):
    small, main, ghost = collections.OrderedDict(), collections.OrderedDict(), collections.OrderedDict(); lim = max(10, slots//10); h = f = 0
    def evict(sel):
        while True:
            if len(small) >= lim or not main:
                k, n = next(iter(small.items())); del small[k]
                if n > 0 or k in sel: main[k] = 0; continue
                ghost[k] = 1
                if len(ghost) > slots: ghost.popitem(last=False)
                return
            k, n = next(iter(main.items())); del main[k]
            if n > 0 or k in sel: main[k] = max(0, n - 1); continue
            return
    for i, t in enumerate(tok):
        for layer in t:
            sel = set(layer)
            for e in layer:
                q = small if e in small else main if e in main else None
                if q is not None: q[e] = min(3, q[e] + 1); h += i >= WARM; continue
                if len(small) + len(main) >= slots: evict(sel)
                if e in ghost: del ghost[e]; main[e] = 0
                else: small[e] = 0
                f += i >= WARM
    n = len(tok) - WARM; return h/n, f/n, 0.0

def best(tok, slots):
    use = collections.defaultdict(list); k = 0
    for t in tok:
        for layer in t:
            k += 1
            for e in layer: use[e].append(k)
    pos = collections.Counter(); cache = set(); h = f = c = 0
    far = lambda e: use[e][pos[e]] if pos[e] < len(use[e]) else 1 << 60
    for i, t in enumerate(tok):
        for layer in t:
            miss = [e for e in layer if e not in cache]
            if i >= WARM: h += len(layer) - len(miss)
            for e in layer: pos[e] += 1
            for e in miss:
                ok = True
                if len(cache) >= slots:
                    v = max((x for x in cache if x not in layer), key=far); ok = far(e) < far(v)
                    if ok: cache.discard(v)
                if ok: cache.add(e)
                if i >= WARM: f += ok; c += not ok
    n = len(tok) - WARM; return h/n, f/n, c/n

if __name__ == "__main__":
    P = {"now": lambda t: now(t, SLOTS)[:3], "2hit-16": lambda t: generic(t, SLOTS, two_hit(16), lru_rank), "2hit-32": lambda t: generic(t, SLOTS, two_hit(32), lru_rank),
         "s3fifo": lambda t: s3fifo(t, SLOTS), "tinylfu": lambda t: generic(t, SLOTS, lambda last, freq, e, i, v: freq[e] > freq[v], lru_rank),
         "quota": lambda t: generic(t, SLOTS, two_hit(32), lru_rank, True), "best": lambda t: best(t, SLOTS)}
    print(f"{SLOTS} slots; hits % (copied into the cache, left to the CPU per token)")
    print(f"{'':9s}" + "".join(f"{n:>22s}" for n in NAMES) + f"{'mean':>10s}")
    for p, fn in P.items():
        r = [fn(T[n]) for n in NAMES]
        print(f"{p:9s}" + "".join(f"{100*h/280:9.1f} ({f:4.0f},{c:4.0f})" for h, f, c in r) + f"{sum(100*x[0]/280 for x in r)/4:10.1f}", flush=True)
    print("\ndistinct experts per layer when K tokens in a row are checked together, and how many of them are misses of a cache with the policy now")
    for K in (1, 2, 3):
        u = {n: [len({e for t in T[n][i:i + K] for e in t[l]}) for i in range(WARM, len(T[n]) - K, K) for l in range(28)] for n in NAMES}
        print(f"  K={K}: " + "  ".join(f"{n} {sum(v)/len(v):5.1f}" for n, v in u.items()))
    print("\nhits % of token 1, 2, 3, ... after a start with an empty cache (mean of the four traces)")
    per = [now(T[n], SLOTS)[3] for n in NAMES]; m = lambda a, b: sum(100*sum(p[a:b])/(b - a)/280 for p in per)/4
    print("  " + "  ".join(f"{a + 1}-{b}: {m(a, b):.0f}" for a, b in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 96), (96, 256), (256, 500))))
