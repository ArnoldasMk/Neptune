#!/usr/bin/env python3
"""Neptune benchmark: start llama-server, time fixed prompts, append one CSV row per request.

  bench/bench.py --tag baseline [--tests gen,4k,12k] [--runs 3] [--env K=V ...] -- <llama-server command>

Tests:
  gen   short prompt (~100 tokens) + 256 generated tokens, temperature 0, seed 1, EOS ignored.
        Run r uses prompt r % 3 (code, chat, prose), so an expert cache is never timed on a text it has just seen.
        Compare configurations prompt by prompt.
  4k    4096-token prompt,  8 generated tokens
  12k   12288-token prompt, 8 generated tokens
Prompt caching is off. One untimed request warms the server up.

Every row has the commit, the full command, the environment, and the CPU cores used by other programs during the
request (other_cores). Run it through bench/gpurun.sh, which checks the kernel log afterwards.
"""
import argparse, csv, datetime, json, os, re, shlex, signal, statistics, subprocess, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "bench", "results.csv")
FIELDS = ["time", "tag", "test", "prompt", "run", "prompt_n", "prompt_tps", "gen_n", "gen_tps", "gen_ms_per_tok",
          "wall_s", "other_cores", "vram_mib", "numa_file_gib", "numa_anon_gib", "text_sha", "commit", "env", "cmd", "ram", "paused_s"]
_gib = int(open("/proc/meminfo").readline().split()[1]) / 1048576
RAM = "224 GB, channel A one module short" if _gib < 235 else f"{round(_gib)} GiB visible, all modules"   # 7 modules show as 220, 8 as about 251
HZ = os.sysconf("SC_CLK_TCK")


def find_card():
    """device directory of the Vega: the card numbers change between boots"""
    import glob
    for d in sorted(glob.glob("/sys/class/drm/card[0-9]/device")):
        try:
            if open(d + "/vendor").read().strip() == "0x1002" and int(open(d + "/mem_info_vram_total").read()) > 8e9:
                return d
        except OSError:
            pass
    raise SystemExit("no Vega found")


CARD = find_card()


def http(port, path, body=None, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def busy_ticks():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    return sum(v[:3]) + sum(v[5:8])          # user nice system irq softirq steal


def proc_ticks(pid):
    try:
        f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        return int(f[11]) + int(f[12])
    except OSError:
        return 0


def other_cores(seconds=3):
    a = busy_ticks(); time.sleep(seconds)
    return (busy_ticks() - a) / HZ / seconds


def wait_quiet(limit, max_wait):
    t0 = time.time()
    while True:
        o = other_cores()
        if o <= limit:
            return o
        if time.time() - t0 > max_wait:
            if max_wait > 5: print(f"  not quiet after {max_wait} s: {o:.1f} cores busy, measuring anyway", flush=True)
            return o
        time.sleep(5)


def numa_gib(pid):
    """GiB per node of the mapped model files and of anonymous memory of the server"""
    f, a = {}, {}
    try:
        for line in open(f"/proc/{pid}/numa_maps"):
            page = int(m.group(1)) if (m := re.search(r"kernelpagesize_kB=(\d+)", line)) else 4
            tgt = f if ".gguf" in line else a if "anon=" in line else None
            if tgt is None:
                continue
            for n, c in re.findall(r" N(\d)=(\d+)", line):
                tgt[n] = tgt.get(n, 0) + int(c) * page / 2**20
    except OSError:
        pass
    s = lambda d: " ".join(f"N{k}={v:.1f}" for k, v in sorted(d.items()))
    return s(f), s(a)


def junction():
    import glob
    return int(open(glob.glob(CARD + "/hwmon/hwmon*/temp2_input")[0]).read()) / 1000


def cool_down(limit=70, max_wait=120):
    t0 = time.time()
    while junction() > limit and time.time() - t0 < max_wait:
        time.sleep(2)


def paused(tag, since):
    """seconds that gpurun.sh stopped the server because of heat, after the time since"""
    total, start = 0, None
    try:
        for line in open(os.path.join(ROOT, "logs", tag + ".temps")):
            w = line.split()
            if w[0] == "PAUSED": start = int(w[1])
            elif w[0] == "RESUMED" and start and start >= since - 1: total, start = total + int(w[1]) - start, None
    except OSError:
        pass
    return total


def vram():
    try:
        return int(open(CARD + "/mem_info_vram_used").read()) // 2**20
    except OSError:
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tests", default="gen,4k")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--port", type=int, default=8911)
    ap.add_argument("--quiet-cores", type=float, default=2.0, help="wait until other programs use at most this many cores")
    ap.add_argument("--max-wait", type=float, default=60)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    binary = next(c for c in cmd if c.endswith("llama-server"))
    src = os.path.dirname(os.path.abspath(binary)).split("/build")[0]
    git = lambda *x: subprocess.run(["git", "-C", src, *x], capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "--short=9", "HEAD") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no", "ggml", "src", "common", "tools") else "")
    if os.path.exists(src + "/COMMIT"): commit = open(src + "/COMMIT").read().strip()   # a copy by freeze.sh
    env = dict(os.environ, **dict(e.split("=", 1) for e in a.env))
    full = cmd + ["--host", "127.0.0.1", "--port", str(a.port)]
    log = open(os.path.join(ROOT, "logs", f"server-{a.tag}.log"), "w")
    log.write(" ".join(a.env) + " " + shlex.join(full) + "\n"); log.flush()
    srv = subprocess.Popen(full, stdout=log, stderr=subprocess.STDOUT, env=env)
    rows = []
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                print(f"{a.tag}: server exited with {srv.returncode}, see {log.name}"); return 2
            try:
                if http(a.port, "/health", timeout=5).get("status") == "ok":
                    break
            except Exception:
                pass
            if time.time() - t0 > 900:
                print(f"{a.tag}: server not ready after 900 s"); return 3
            time.sleep(1)
        load_s = time.time() - t0
        toks = lambda s: http(a.port, "/tokenize", {"content": s, "add_special": True})["tokens"]
        data = os.path.join(ROOT, "bench", "data")
        short = {n: toks(open(f"{data}/short_{n}.txt").read()) for n in ("code", "chat", "prose")}
        long_ = toks(open(f"{data}/long.txt").read()) if set(a.tests.split(",")) & {"4k", "12k"} else []
        ask = lambda p, n: http(a.port, "/completion", {"prompt": p, "n_predict": n, "temperature": 0, "seed": 1,
                                                        "cache_prompt": False, "ignore_eos": True})
        ask(toks("The quick brown fox jumps over the lazy dog. " * 6), 32)
        nf, na = numa_gib(srv.pid)
        print(f"{a.tag}: commit {commit}, ready after {load_s:.0f} s, VRAM {vram()} MiB, model pages {nf or '-'}, anon {na or '-'}", flush=True)
        for test in a.tests.split(","):
            for r in range(a.runs):
                if test == "gen":
                    name = ("code", "chat", "prose")[r % 3]; prompt, n = short[name], a.gen
                else:
                    k = {"4k": 4096, "12k": 12288}[test]; name = f"long+{r}"; prompt, n = long_[r * 512:r * 512 + k], 8
                    if len(prompt) < k:
                        raise SystemExit("bench/data/long.txt is too short")
                cool_down()
                quiet = wait_quiet(a.quiet_cores, a.max_wait)
                b0, p0, w0 = busy_ticks(), proc_ticks(srv.pid), time.time()
                res = ask(prompt, n); w = time.time() - w0
                oth = ((busy_ticks() - b0) - (proc_ticks(srv.pid) - p0)) / HZ / w
                t = res["timings"]
                import hashlib
                row = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), tag=a.tag, test=test, prompt=name, run=r,
                           prompt_n=t["prompt_n"], prompt_tps=round(t["prompt_per_second"], 2), gen_n=t["predicted_n"],
                           gen_tps=round(t["predicted_per_second"], 3), gen_ms_per_tok=round(t["predicted_per_token_ms"], 3),
                           wall_s=round(w, 2), other_cores=round(oth, 1), vram_mib=vram(), numa_file_gib=nf, numa_anon_gib=na,
                           text_sha=hashlib.sha1(res["content"].encode()).hexdigest()[:10], commit=commit, env=" ".join(a.env), cmd=shlex.join(cmd), ram=RAM, paused_s=paused(a.tag, w0))
                rows.append(row)
                new = not os.path.exists(a.csv)
                with open(a.csv, "a", newline="") as f:
                    wr = csv.DictWriter(f, FIELDS)
                    if new: wr.writeheader()
                    wr.writerow(row)
            sel = [x for x in rows if x["test"] == test and not x["paused_s"]]
            if not sel: print(f"  {test}: every run was paused because of heat"); continue
            key = "gen_tps" if test == "gen" else "prompt_tps"
            v = [x[key] for x in sel]
            print(f"  {test:4s} {key} median {statistics.median(v):8.2f}  min {min(v):8.2f}  max {max(v):8.2f}  n={len(v)}"
                  f"  other cores {max(x['other_cores'] for x in sel):.1f}  sha {' '.join(x['text_sha'][:6] for x in sel)}", flush=True)
    finally:
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
