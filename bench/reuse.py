#!/usr/bin/env python3
"""usage: bench/reuse.py [tokens of the document]    Does the server process only the new tokens? Uses bench/serve.sh on port 8912 with its own cache folder.

Chat with a long document: first question, follow-up, edited follow-up, edit in the middle of the document, back to the first
conversation, restart and follow-up. For each step: tokens processed, tokens kept, time.
"""
import json, os, shutil, signal, subprocess, sys, time, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); PORT = 8912
size = int(sys.argv[1]) if len(sys.argv) > 1 else 24000
env = dict(os.environ, NEPTUNE_CACHE=os.path.join(ROOT, "logs", "reuse-cache")); shutil.rmtree(env["NEPTUNE_CACHE"], ignore_errors=True)
signal.signal(signal.SIGTERM, lambda *x: sys.exit(1))
def req(path, body=None, t=7200):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=t))
def start():
    global srv; log = open("logs/server-reuse.log", "a"); t = time.time()
    srv = subprocess.Popen(["bench/serve.sh", "--port", str(PORT), *sys.argv[2:]], stdout=log, stderr=subprocess.STDOUT, env=env)
    while True:
        try: req("/health", t=3); break
        except OSError:
            if srv.poll() is not None: sys.exit("server exited")
            time.sleep(0.5)
    print(f"server ready after {time.time()-t:.0f} s", flush=True)
def stop():
    srv.send_signal(signal.SIGINT); srv.wait(180)
def chat(name, msgs, n=250):
    t0 = time.time(); r = req("/v1/chat/completions", dict(messages=msgs, max_tokens=n, temperature=0, chat_template_kwargs=dict(reasoning_effort="low"))); t = r["timings"]; m = r["choices"][0]["message"]
    print(f"{name:42s} processed {t['prompt_n']:6d}  kept {t.get('cache_n', 0):6d}  prompt {t['prompt_ms']/1e3:7.1f} s  total {time.time()-t0:7.1f} s | {(m.get('content') or '')[:70]!r}", flush=True); return m
def keep(m, reasoning=True):
    r = dict(role="assistant", content=m.get("content") or "")
    if reasoning and m.get("reasoning_content"): r["reasoning_content"] = m["reasoning_content"]
    return r
open("logs/server-reuse.log", "w").close(); start()
try:
    words = open("bench/data/deep.txt").read(); tok = req("/tokenize", dict(content=words))["tokens"][:size]; doc = req("/detokenize", dict(tokens=tok))["content"]
    q1 = [dict(role="user", content="Here are some files:\n" + doc + "\n\nIn one short sentence: what is this project?")]
    a1 = chat("1 first question", q1); h = q1 + [keep(a1)]
    a2 = chat("2 follow-up", h + [dict(role="user", content="Name one file from the text. Only the name.")]); h2 = h + [dict(role="user", content="Name one file from the text. Only the name."), keep(a2)]
    chat("3 second follow-up", h2 + [dict(role="user", content="And another one?")])
    chat("3b follow-up, app drops the reasoning", q1 + [keep(a1, False), dict(role="user", content="Name one folder from the text. Only the name.")])
    chat("4 last message edited", h2 + [dict(role="user", content="Which programming language is used most? One word.")])
    chat("5 first question edited (end of message)", [dict(role="user", content=q1[0]["content"].replace("In one short sentence: what is this project?", "What license does it have? One short sentence."))])
    mid = len(doc) // 2; d2 = doc[:mid] + " [EDITED HERE] " + doc[mid:]
    chat("6 edited in the middle of the document", [dict(role="user", content="Here are some files:\n" + d2 + "\n\nIn one short sentence: what is this project?")])
    chat("7 back to conversation 1", h2 + [dict(role="user", content="And another one?")])
    t = time.time(); stop(); print(f"server stopped in {time.time()-t:.0f} s"); start()
    chat("8 follow-up after a restart", h2 + [dict(role="user", content="And another one? Only the name.")])
finally:
    srv.poll() is None and stop()
