#!/usr/bin/env python3
"""Neptune benchmark with a long context. The context grows step by step, so jobs get longer only gradually.

  bench/deep.py --tag T [--env K=V ...] [--depths 4096,32768,65536,120000] [--save NAME | --load NAME] -- <llama-server command>

At each depth it reads the text up to that depth (fill), then appends 2048 new tokens (prompt speed at this depth) and generates
--gen tokens (generation speed at this depth), --runs times with other text. Every measurement goes back to the same depth.
--save keeps the slot with its checkpoints in models-local/slots, --load starts from it. Needs --slot-save-path (added here).
Clocks of the card are read every 50 ms. The first line of each depth also shows how many tokens were really processed.
"""
import argparse, csv, datetime, hashlib, json, os, shlex, signal, statistics, subprocess, sys, threading, time, urllib.error
import glob
from bench import CARD, ROOT, RAM, http, vram, cool_down, wait_quiet, paused, busy_ticks, proc_ticks, HZ, junction

CSV = os.path.join(ROOT, "bench", "results-deep.csv")
SLOTS = os.path.join(ROOT, "models-local", "slots")
FIELDS = ["time", "tag", "depth", "test", "run", "new_n", "cached_n", "prompt_tps", "gen_n", "gen_tps", "gen_ms_per_tok", "draft_n", "draft_ok",
          "sclk_mhz", "mclk_mhz", "busy_pct", "watts", "junction_max", "other_cores", "vram_mib", "text_sha", "commit", "env", "cmd", "ram", "paused_s"]
HW = glob.glob(CARD + "/hwmon/hwmon*")[0]
rd = lambda f: int(open(f).read())
PW = HW + ("/power1_average" if os.path.exists(HW + "/power1_average") else "/power1_input")


class Clocks(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.on = True; self.v = []
    def run(self):
        while self.on:
            try:
                self.v.append((rd(HW + "/freq1_input") / 1e6, rd(HW + "/freq2_input") / 1e6, rd(HW + "/../../gpu_busy_percent"),
                               rd(PW) / 1e6, rd(HW + "/temp2_input") / 1e3))
            except OSError:
                pass
            time.sleep(0.05)
    def stop(self):
        self.on = False; self.join()
        c = list(zip(*self.v)) or [[0]] * 5
        return dict(sclk_mhz=round(statistics.mean(c[0])), mclk_mhz=round(statistics.mean(c[1])), busy_pct=round(statistics.mean(c[2])),
                    watts=round(statistics.mean(c[3])), junction_max=round(max(c[4])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--depths", default="4096,32768,65536,120000"); ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tests", default="gen,prompt"); ap.add_argument("--gen", type=int, default=128); ap.add_argument("--new", type=int, default=2048)
    ap.add_argument("--save"); ap.add_argument("--load"); ap.add_argument("--port", type=int, default=8911); ap.add_argument("--max-wait", type=float, default=90); ap.add_argument("--max-other", type=float, default=6); ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--text", default="bench/data/deep.txt"); ap.add_argument("--hook", help="command run during the last generation of a depth")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(); cmd = a.cmd[1:] if a.cmd[0] == "--" else a.cmd
    os.makedirs(SLOTS, exist_ok=True); signal.signal(signal.SIGTERM, lambda *x: sys.exit(1))
    binary = next(c for c in cmd if c.endswith("llama-server")); src = os.path.dirname(os.path.abspath(binary)).split("/build")[0]
    git = lambda *x: subprocess.run(["git", "-C", src, *x], capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "--short=9", "HEAD") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no", "ggml", "src", "common", "tools") else "")
    if os.path.exists(src + "/COMMIT"): commit = open(src + "/COMMIT").read().strip()   # a copy by freeze.sh
    full = cmd + ["--host", "127.0.0.1", "--port", str(a.port), "--slot-save-path", SLOTS + "/"]
    log = open(os.path.join(ROOT, "logs", f"server-{a.tag}.log"), "w"); log.write(" ".join(a.env) + " " + shlex.join(full) + "\n"); log.flush()
    try:
        http(a.port, "/health", timeout=2); raise SystemExit(f"a server already answers on port {a.port}")
    except (urllib.error.URLError, OSError): pass
    t0 = time.time(); srv = subprocess.Popen(full, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, **dict(e.split("=", 1) for e in a.env)), start_new_session=True)
    def ask(tokens, n, **kw):
        return http(a.port, "/completion", dict(prompt=tokens, n_predict=n, temperature=0, seed=1, cache_prompt=True, ignore_eos=True, id_slot=0, **kw), 7200)
    try:
        while True:
            try: http(a.port, "/health", timeout=5); break
            except (urllib.error.URLError, OSError):
                if srv.poll() is not None: print("server exited", srv.returncode); return 2
                time.sleep(0.5)
        print(f"{a.tag}: commit {commit}, ready after {time.time()-t0:.0f} s, VRAM {vram()} MiB", flush=True)
        text = http(a.port, "/tokenize", dict(content=open(os.path.join(ROOT, a.text)).read()))["tokens"]
        rows = []
        def record(depth, test, run, res, clk, w0, b0, p0):
            t = res["timings"]; w = time.time() - w0
            row = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), tag=a.tag, depth=depth, test=test, run=run, new_n=t["prompt_n"],
                       cached_n=t.get("cache_n", -1), prompt_tps=round(t["prompt_per_second"], 2), gen_n=t["predicted_n"], gen_tps=round(t["predicted_per_second"], 3),
                       gen_ms_per_tok=round(t["predicted_per_token_ms"], 2), draft_n=t.get("draft_n", 0), draft_ok=t.get("draft_n_accepted", 0), **clk,
                       other_cores=round(((busy_ticks() - b0) - (proc_ticks(srv.pid) - p0)) / HZ / w, 1), vram_mib=vram(),
                       text_sha=hashlib.sha1(res["content"].encode()).hexdigest()[:10], commit=commit, env=" ".join(a.env), cmd=shlex.join(cmd), ram=RAM, paused_s=paused(a.tag, w0))
            rows.append(row); new = not os.path.exists(CSV)
            with open(CSV, "a", newline="") as f:
                wr = csv.DictWriter(f, FIELDS); new and wr.writeheader(); wr.writerow(row)
            return row
        def timed(depth, test, run, tokens, n):
            # a run that other programs disturbed is kept in the CSV and repeated
            for attempt in range(1 if test == "fill" else a.tries):
                if attempt: ask(text[:depth], 1)   # the server still has the tokens of the disturbed run
                cool_down(); wait_quiet(5.0, a.max_wait); w0, b0, p0 = time.time(), busy_ticks(), proc_ticks(srv.pid); c = Clocks(); c.start()
                res = ask(tokens, n); r = record(depth, test, run, res, c.stop(), w0, b0, p0)
                if r["other_cores"] <= a.max_other: break
                print(f"    disturbed: {r['other_cores']} other cores, {r['gen_tps'] if test == 'gen' else r['prompt_tps']} tok/s", flush=True)
            return r
        if a.load:
            t = time.time(); r = http(a.port, "/slots/0?action=restore", dict(filename=a.load)); print(f"  slot loaded: {r.get('n_restored')} tokens in {time.time()-t:.1f} s", flush=True)
        for depth in map(int, a.depths.split(",")):
            if len(text) < depth + a.runs * a.new: raise SystemExit(f"text too short: {len(text)} tokens")
            r = timed(depth, "fill", 0, text[:depth], 1)
            print(f"  {depth:6d} fill    {r['prompt_tps']:7.1f} tok/s for {r['new_n']} new tokens ({r['cached_n']} kept), junction max {r['junction_max']} C, paused {r['paused_s']} s", flush=True)
            for test in a.tests.split(","):
                sel = []
                for k in range(a.runs):
                    if test == "gen":
                        hook = subprocess.Popen(a.hook, shell=True) if a.hook and k == a.runs - 1 else None
                        sel.append(timed(depth, test, k, text[:depth] + text[depth + 7 * k:depth + 7 * k + 4], a.gen)); hook and hook.wait()
                    else:
                        sel.append(timed(depth, test, k, text[:depth] + text[depth + k * a.new:depth + (k + 1) * a.new], 1))
                key = "gen_tps" if test == "gen" else "prompt_tps"; ok = [x for x in sel if not x["paused_s"]] or sel; v = [x[key] for x in ok]
                m = lambda f: round(statistics.mean(x[f] for x in ok))
                extra = f" drafts {sum(x['draft_ok'] for x in ok)}/{sum(x['draft_n'] for x in ok)}" if any(x["draft_n"] for x in ok) else ""
                print(f"  {depth:6d} {test:7s} {statistics.median(v):7.2f} tok/s  min {min(v):.2f} max {max(v):.2f} n={len(v)}  new {ok[0]['new_n']} kept {ok[0]['cached_n']}  sclk {m('sclk_mhz')} mclk {m('mclk_mhz')}"
                      f" busy {m('busy_pct')}% {m('watts')} W  max {max(x['junction_max'] for x in ok)} C  other {max(x['other_cores'] for x in ok):.1f}  sha {' '.join(x['text_sha'][:4] for x in ok)}{extra}", flush=True)
        if a.save:
            ask(text[:depth], 1); t = time.time(); r = http(a.port, "/slots/0?action=save", dict(filename=a.save)); print(f"  slot saved: {r.get('n_saved')} tokens, {r.get('n_written',0)/2**20:.0f} MiB in {time.time()-t:.1f} s", flush=True)
    finally:
        # the whole group, with a wrapper like perf or strace
        os.killpg(srv.pid, signal.SIGINT)
        try: srv.wait(90)
        except subprocess.TimeoutExpired: pass
        try: os.killpg(srv.pid, signal.SIGKILL)
        except ProcessLookupError: pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
