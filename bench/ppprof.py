#!/usr/bin/env python3
"""usage: bench/ppprof.py <server log> [n]    GPU time per prompt ubatch by operation, from GGML_VK_PERF_LOGGER=1 (graphs over 1 s)"""
import re, sys, collections
t = open(sys.argv[1], errors="replace").read(); top = int(sys.argv[2]) if len(sys.argv) > 2 else 16
acc = collections.defaultdict(lambda: [0, 0.0]); n = tot = 0
for b in t.split("Vulkan Timings:")[1:]:
    m = re.search(r"Total time: ([\d.e+]+) us", b)
    if not m or float(m.group(1)) < 1e6: continue
    n += 1; tot += float(m.group(1))
    for l in b[:m.start()].split("\n"):
        k = re.match(r"(.+?): (\d+) x ([\d.e+-]+) us(?: = ([\d.e+-]+) us)?", l.strip())
        if k: c = int(k.group(2)); a = acc[re.sub(r"\b1\d{5}\b|\b10[012]\d\b", "N", k.group(1))]; a[0] += c; a[1] += float(k.group(4)) if k.group(4) else c * float(k.group(3))
print(f"ubatches {n}, mean {tot/n/1e6:.2f} s")
for k, (c, v) in sorted(acc.items(), key=lambda x: -x[1][1])[:top]: print(f"{v/n/1e3:8.1f} ms {c/n:6.1f}x  {k[:130]}")
