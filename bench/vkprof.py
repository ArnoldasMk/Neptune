#!/usr/bin/env python3
"""usage: bench/vkprof.py <server log> [n lines]   Mean GPU time per token by operation, from GGML_VK_PERF_LOGGER=1 (graphs under 150 ms)."""
import re, sys, collections
t = open(sys.argv[1], errors="replace").read(); top = int(sys.argv[2]) if len(sys.argv) > 2 else 40
acc = collections.defaultdict(lambda: [0, 0.0]); n = tot = 0
for b in t.split("Vulkan Timings:")[1:]:
    m = re.search(r"Total time: ([\d.e+]+) us", b)
    if not m or float(m.group(1)) > 150000: continue
    n += 1; tot += float(m.group(1))
    for l in b[:m.start()].split("\n"):
        k = re.match(r"(.+?): (\d+) x ([\d.e+-]+) us(?: = ([\d.e+-]+) us)?", l.strip())
        if k:
            c = int(k.group(2)); a = acc[k.group(1)]; a[0] += c; a[1] += float(k.group(4)) if k.group(4) else c * float(k.group(3))
print(f"graphs {n}, mean total {tot/n/1000:.2f} ms")
for k, (c, v) in sorted(acc.items(), key=lambda x: -x[1][1])[:top]:
    print(f"{v/n/1000:7.3f} ms {c/n:6.1f}x {v/c:7.1f} us  {k[:130]}")
