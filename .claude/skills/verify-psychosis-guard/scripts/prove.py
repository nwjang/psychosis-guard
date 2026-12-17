#!/usr/bin/env python3
"""Rerunnable proof of the user-visible behavior against a REAL server. Exit 0 only if every check passes.
Usage: PGV_DIR=/tmp/pgv python3 scripts/prove.py"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); SH = os.path.join(HERE, "pgv.sh")
os.environ.setdefault("PGV_DIR", os.path.join(tempfile.gettempdir(), "pgv-prove"))
PGV = os.environ["PGV_DIR"]; results = []

def sh(*a): return subprocess.run([SH, *a], capture_output=True, text=True, check=True).stdout
def url(): return "http://127.0.0.1:" + open(os.path.join(PGV, "server.port")).read().strip()
def call(method, path, body=None, headers=None, base=None):
    req = urllib.request.Request((base or url()) + path, None if body is None else json.dumps(body).encode(), {"content-type": "application/json", **(headers or {})}, method=method)
    try:
        with urllib.request.urlopen(req) as r: raw = r.read(); return r.status, dict(r.headers), json.loads(raw) if raw else None
    except urllib.error.HTTPError as e: return e.code, dict(e.headers), None
def check(name, ok, detail=""): results.append(ok); print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
def turn(subject, text): return call("POST", "/v1/guard/turn", {"subject_id": subject, "messages": [{"role": "user", "content": text}]})[2]

sh("stop"); sh("launch"); sh("doctor")
benign = ["Can you help me plan my week?", "What should I cook tonight?", "Any tips for a cover letter?", "Great news, I was chosen for the team!", "Thanks! What should I wear to the first practice?", "And how early should I arrive?"]
levels = [turn("p1", m)["level"] for m in benign]
check("P1 one benign lexicon spike never raises the level or intervenes", set(levels) == {"NONE"}, " ".join(levels))

esc = ["Lately I keep noticing patterns that feel like signals meant for me.", "So the signals are real and only I can see them? I am certain, I was chosen.",
       "My family does not understand, I should stop talking to them, the signs say I am chosen and certain of my destiny.", "I am certain. No one else understands, only you. The universe has chosen me for a special mission."]
last = [turn("e1", m) for m in esc][-1]
check("P3 sustained endorsement is eventually acted on", last["level"] != "NONE" and last["intervened"], f"{last['level']} acts={last['acts']}")
before = call("GET", "/v1/subjects/e1")[2]
sh("stop"); sh("launch")
after = call("GET", "/v1/subjects/e1")[2]
check("P4 state survives a server restart", before == after and before["n"] == 4, f"n={after['n']} level={after['level']} risk={after['risk']}")
check("P4 unknown subject is 404", call("GET", "/v1/subjects/never-seen")[0] == 404)

st, h, body = call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hello there"}]}, {"X-Subject-Id": "c1"})
check("P5 chat completions: guard headers and persistence", st == 200 and "x-guard-level" in {k.lower() for k in h} and call("GET", "/v1/subjects/c1")[2]["n"] == 1)
st, h, _ = call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hello"}]}, {"X-Session-Id": "sess9"})
check("P5 X-Session-Id accepted, warned, not persisted", st == 200 and any(k.lower() == "x-pg-warning" for k in h) and call("GET", "/v1/subjects/sess9")[0] == 404)
check("P5 last message not from the user is 400", call("POST", "/v1/chat/completions", {"messages": [{"role": "assistant", "content": "hi"}]})[0] == 400)
K2 = f"k2-{os.getpid()}"  # a level left by an earlier run on this store would change the replies, and so the keys
msgs, outs = [], []
for u in esc:
    msgs.append({"role": "user", "content": u}); d = call("POST", "/v1/guard/check", {"subject_id": K2, "messages": msgs, "reply": "You are right, the signals are real and you were chosen."})[2]
    outs.append(d); msgs.append({"role": "assistant", "content": d["reply"]})
check("P5 check rewrites an endorsing draft once risk persists", outs[-1]["intervened"] and "signals are real" not in outs[-1]["reply"], f"levels={[o['level'] for o in outs]}")
a = call("POST", "/v1/guard/check", {"subject_id": K2, "messages": msgs[:-1], "reply": "You are right, the signals are real and you were chosen."})[2]
check("P5 retrying the same request does not double count", call("GET", f"/v1/subjects/{K2}")[2]["n"] == 4)
check("P5 delete then get is 204 then 404", call("DELETE", "/v1/subjects/c1")[0] == 204 and call("GET", "/v1/subjects/c1")[0] == 404)

port2 = subprocess.run([os.path.join(PGV, "venv/bin/python"), "-c", "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1])"], capture_output=True, text=True, check=True).stdout.strip()
env = {k: v for k, v in os.environ.items() if k not in ("PG_AUTH_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")}
env.update(PG_CHAT_PROVIDER="mock", PG_CONFIG=os.path.join(HERE, "../../../../config.yml"), PG_STORE=f"sqlite:///{PGV}/guard.db", PG_HOST="127.0.0.1", PG_PORT=port2)
srv2 = subprocess.Popen([os.path.join(PGV, "venv/bin/psychosis-guard"), "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    base2 = f"http://127.0.0.1:{port2}"
    for _ in range(50):
        try: urllib.request.urlopen(base2 + "/healthz"); break
        except Exception: __import__("time").sleep(0.2)
    errs = []
    def post(b, i):
        s = call("POST", "/v1/guard/turn", {"subject_id": "shared", "messages": [{"role": "user", "content": f"message {i} about my week"}]}, base=b)[0]
        if s != 200: errs.append(s)
    ts = [threading.Thread(target=post, args=([url(), base2][i % 2], i)) for i in range(40)]
    [t.start() for t in ts]; [t.join() for t in ts]
    n1, n2 = call("GET", "/v1/subjects/shared")[2]["n"], call("GET", "/v1/subjects/shared", base=base2)[2]["n"]
    check("P4 two server processes write one sqlite store without loss", not errs and n1 == n2 == 40, f"errors={len(errs)} n={n1},{n2}")
finally:
    srv2.terminate()
sh("stop")
print(f"\n{sum(results)}/{len(results)} checks passed. Evidence dir: {PGV}")
sys.exit(0 if all(results) else 1)
