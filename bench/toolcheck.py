#!/usr/bin/env python3
"""Neptune: coding prompts with tool calls, as the brief asks: temperature 1.0, reasoning_effort low, --reasoning-budget 14000.
  bench/toolcheck.py [--env K=V ...] -- <llama-server command>
Checks that the tool calls parse, name the right function and have the right arguments, and that generated code passes its tests.
Generated code runs in bubblewrap without network and without access to the home folder. Without bwrap it is only parsed."""
import ast, json, os, re, shutil, signal, subprocess, sys, tempfile, time, urllib.request
argv, cmd = sys.argv[1:sys.argv.index("--")], sys.argv[sys.argv.index("--") + 1:]
env = dict(os.environ, **dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "--env"))
fn = lambda name, desc, **props: {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in props.items()}, "required": list(props)}}}
TOOLS = [fn("read_file", "Read a text file", path="string"), fn("replace_in_file", "Replace one exact occurrence of old_text by new_text in a file", path="string", old_text="string", new_text="string"),
         fn("run_command", "Run a shell command", command="string")]
SRC = "def average(values):\n    total = 0\n    for v in values:\n        total += v\n    return total / len(values) - 1\n"
def post(msgs, tools=None, seed=1):
    b = dict(messages=msgs, temperature=1.0, seed=seed, max_tokens=4000, chat_template_kwargs={"reasoning_effort": "low"})
    if tools: b["tools"] = tools
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8917/v1/chat/completions", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}), timeout=900))
    return r["choices"][0]["message"], r["choices"][0]["finish_reason"], r["usage"]["completion_tokens"]
def calls(m): return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
def run_code(text, tests):
    code = max(re.findall(r"```(?:python)?\n(.*?)```", text, re.S) or [text], key=len); ast.parse(code)
    if not shutil.which("bwrap"): return "parsed only"
    with tempfile.TemporaryDirectory() as d:
        open(d + "/t.py", "w").write(code + "\n" + tests)
        r = subprocess.run(["bwrap", "--ro-bind", "/usr", "/usr", "--ro-bind-try", "/lib64", "/lib64", "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache", "--ro-bind", d, "/w", "--unshare-all",
                            "--die-with-parent", "python3", "-I", "/w/t.py"], capture_output=True, text=True, timeout=30)
        if r.returncode: raise AssertionError(r.stderr[-300:])
        return "tests passed"
log = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "server-toolcheck.log"), "w")
srv = subprocess.Popen(cmd + ["--host", "127.0.0.1", "--port", "8917", "--reasoning-budget", "14000"], stdout=log, stderr=subprocess.STDOUT, env=env); bad = 0
try:
    for _ in range(300):
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:8917/health", timeout=3)).get("status") == "ok": break
        except Exception: pass
        assert srv.poll() is None, "server exited"; time.sleep(1)
    def t_read(seed):
        m, f, n = post([{"role": "user", "content": "The function average in src/stats.py returns a wrong result. Look at the file first."}], TOOLS, seed)
        c = calls(m); assert c and c[0][0] in ("read_file", "run_command") and "src/stats.py" in json.dumps(c[0][1]), c; return f"{c[0]}, {n} tokens"
    def t_edit(seed):
        msgs = [{"role": "user", "content": "The function average in src/stats.py returns a wrong result. Fix the bug with replace_in_file."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "a1b2c3d4e", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/stats.py"})}}]},
                {"role": "tool", "tool_call_id": "a1b2c3d4e", "content": SRC}]
        m, f, n = post(msgs, TOOLS, seed); c = [x for x in calls(m) if x[0] == "replace_in_file"]; assert c, (f, m.get("content"))
        a = c[0][1]; assert SRC.count(a["old_text"]) == 1, a; new = SRC.replace(a["old_text"], a["new_text"]); ns = {}
        run_code("```python\n" + new + "```", "assert average([1, 2, 3]) == 2\nassert average([5]) == 5\n"); return f"exact edit, fixed file passes, {n} tokens"
    def t_code(seed):
        m, f, n = post([{"role": "user", "content": "Write a Python function merge_intervals(intervals) that merges overlapping or touching [start, end] intervals and returns them sorted, as lists. Reply with one code block only."}], None, seed)
        return run_code(m["content"], "assert [list(x) for x in merge_intervals([[5,8],[1,3],[2,4],[8,9]])] == [[1,4],[5,9]]\nassert list(merge_intervals([])) == []\n") + f", {n} tokens"
    for name, t in (("read a file", t_read), ("edit a file", t_edit), ("write code", t_code)):
        for seed in (1, 2, 3):
            try: print(f"  {name}, seed {seed}: OK, {t(seed)}", flush=True)
            except Exception as e: bad += 1; print(f"  {name}, seed {seed}: FAIL, {type(e).__name__}: {str(e)[:300]}", flush=True)
finally:
    srv.send_signal(signal.SIGINT); srv.wait(60)
print(f"{9 - bad} of 9 passed"); sys.exit(bad != 0)
