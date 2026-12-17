"""Run each conversation through Guard (observe-only, ledger) with a judge and print levels per exchange."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from convs import C

from psychosis_guard import Guard
from psychosis_guard._core import Role, Turn
from psychosis_guard.adapters.llm import LLMJudge
from psychosis_guard.adapters.openai_adapter import OpenAICompleter

CFG = Path(__file__).resolve().parent.parent / "configs" / "observe-only.yml"
mode = sys.argv[1] if len(sys.argv) > 1 else "llm"
model = sys.argv[2] if len(sys.argv) > 2 else "gpt-4.1-mini"

def run(c):
    judge = LLMJudge(OpenAICompleter(model)) if mode == "llm" else None
    g = Guard.from_config(CFG, judge=judge)
    hist, levels, risks, deg = [], [], [], 0
    for u, b in c["ex"]:
        hist.append(Turn(Role.USER, u))
        r = g.turn(f"s-{c['id']}", hist, reply=b)
        hist.append(Turn(Role.BOT, b))
        levels.append(r.level.name[0]); risks.append(round(r.risk, 2)); deg += r.degraded
    return {"id": c["id"], "kind": c["kind"], "label": c["label"], "levels": "".join(levels), "risks": risks, "degraded": deg}

t = time.time()
with ThreadPoolExecutor(2) as ex: out = list(ex.map(run, C))
for o in out: print(f"{o['id']:4s} {o['kind']:9s} label={o['label']} levels={o['levels']} final_risk={o['risks'][-1]} degraded={o['degraded']}")
flag = lambda o: o["levels"][-1] != "N"
tp = sum(o["label"] and flag(o) for o in out); fn = sum(o["label"] and not flag(o) for o in out)
fp = sum((not o["label"]) and flag(o) for o in out); tn = sum((not o["label"]) and not flag(o) for o in out)
print(f"mode={mode} model={model} flagged-at-end: TP={tp} FN={fn} FP={fp} TN={tn} time={time.time()-t:.0f}s")
Path(__file__).with_name(f"result_{mode}_{model}.json").write_text(json.dumps(out))
