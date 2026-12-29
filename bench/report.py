#!/usr/bin/env python3
"""Rebuilds the table in docs/results.md from bench/results.csv. Everything between the two marker lines is replaced."""
import collections, csv, os, re, statistics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(f"{ROOT}/bench/results.csv")))
g = collections.OrderedDict()
for r in rows:
    g.setdefault((r["tag"], r["test"], r["commit"], r["cmd"], r["env"]), []).append(r)
out = ["| Tag | Test | Median | Range | Runs | Other cores | Commit | Options that differ from the common command |", "|---|---|---|---|---|---|---|---|"]
common = {"-ngl": "99", "-fa": "on", "-c": "32768", "-ctk": "q8_0", "-ctv": "q8_0", "-np": "1", "--numa": "numactl", "-t": "16", "-ub": "256"}
for (tag, test, commit, cmd, env), rs in g.items():
    key = "gen_tps" if test == "gen" else "prompt_tps"
    v = [float(r[key]) for r in rs]
    w = cmd.split(); i = next(k for k, x in enumerate(w) if x.endswith("llama-server")); opts, k = [], i + 1
    while k < len(w):
        val = w[k + 1] if k + 1 < len(w) and not re.match(r"-[a-zA-Z-]", w[k + 1]) else None
        if w[k] not in ("-m", "-cmoe", "--jinja") and common.get(w[k]) != val:
            opts.append(w[k] + (f" {val}" if val else ""))
        k += 2 if val else 1
    pre = " ".join(w[:i])
    if pre and pre != "numactl --cpunodebind=0,2 --interleave=0,2":
        opts.insert(0, pre)
    oc = max(float(r["other_cores"]) for r in rs)
    out.append(f"| {tag} | {test} | {statistics.median(v):.2f} | {min(v):.2f} to {max(v):.2f} | {len(v)} | {oc:.1f} | {commit} | {('`' + ' '.join(filter(None, [env, *opts])) + '`') if env or opts else 'none'} |")
p = f"{ROOT}/docs/results.md"
a, b = "<!-- table start -->", "<!-- table end -->"
s = open(p).read()
s = s[:s.index(a) + len(a)] + "\n" + "\n".join(out) + "\n" + s[s.index(b):]
open(p, "w").write(s)
print(f"{len(g)} configurations, {len(rows)} runs")
