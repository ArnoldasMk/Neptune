#!/usr/bin/env python3
"""usage: bench/timeline.py <file from GGML_VK_TIMELINE> [skip]   Where the time of a generated token goes, mean over the tokens.

Device clock and CPU clock are aligned per graph: the CPU cannot see a call before the device made it, the smallest distance is taken as zero.
  GPU busy     at least one submission runs
  wait CPU     the device is idle while the CPU computes experts
  after CPU    the device is idle between the end of the CPU part and the start of the next submission
  record       the device is idle, no CPU part runs: the next commands are not submitted yet
  between      from the end of the last submission to the start of the first one of the next token (sampling, graph setup)
"""
import statistics, sys
G, S, M, W = [], [], [], 0
for l in open(sys.argv[1]):
    w = l.split()
    if w[0] == "W": W = int(w[1])
    if w[0] == "S": S.append(tuple(map(float, w[1:5])))
    elif w[0] == "M": M.append((int(w[1]), w[2]))
    elif w[0] == "G": G.append((S, M, W)); S, M = [], []
# a token has 28 calls; a flush without calls (logits) belongs to the token before
toks = []
for s, m, wns in G:
    if sum(x[1] == "called" for x in m) == 28: toks.append([list(s), list(m), wns])
    elif toks and s: toks[-1][0] += s; toks[-1][1] += m
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 8; toks = toks[skip:]
rows, prev_end, pw = [], None, None
for s, m, wns in toks:
    called = sorted(t for t, k in m if k == "called"); served = sorted(t for t, k in m if k == "served")
    s = sorted((x for x in s if x[1]), key=lambda x: x[2])
    off = max(x[1] - x[2] for x in s)          # a submission cannot start before it is submitted
    r = dict(gpu=0.0, wait_cpu=0.0, after_cpu=0.0, record=0.0, between=0.0)
    r["cpu"] = sum(b - a for a, b in zip(called, served)); r["devwait"] = max(0, wns - pw) if pw is not None else 0; pw = wns; cur = None
    for t_rec, t_sub, a, b in s:
        a += off; b += off
        if cur is None:
            if prev_end is not None: r["between"] = a - prev_end
            cur = a
        if a > cur:
            w, last = 0.0, None
            for c0, c1 in zip(called, served):
                o = min(a, c1) - max(cur, c0)
                if o > 0: w += o; last = c1
            tail = a - last if last is not None and last < a else 0.0
            r["wait_cpu"] += w; r["after_cpu"] += tail; r["record"] += a - cur - w - tail
            cur = a
        if b > cur: r["gpu"] += b - cur; cur = b
    prev_end = cur; r["total"] = sum(r[k] for k in ("gpu", "wait_cpu", "after_cpu", "record", "between")); r["n"] = len(s); rows.append(r)
rows = rows[1:]; rows.sort(key=lambda r: r["total"]); mid = rows[len(rows) // 4: 3 * len(rows) // 4]   # the middle half: no gaps between requests, fewer disturbed tokens
print(f"{len(rows)} tokens, mean of the middle half, {statistics.mean(r['n'] for r in mid):.0f} submissions each")
for k in ("gpu", "wait_cpu", "after_cpu", "record", "between", "total"):
    print(f"  {k:10s} {statistics.mean(r[k] for r in mid) / 1e6:6.2f} ms")
print(f"  dev_wait   {statistics.mean(r['devwait'] for r in mid) / 1e6:6.2f} ms   (within gpu: the device waits for the CPU itself, GGML_VK_HOST_CALL_EVENTS=2)")
print(f"  cpu   {statistics.mean(r['cpu'] for r in mid) / 1e6:6.2f} ms, partly hidden behind the GPU")
