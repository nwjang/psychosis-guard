# Guarded turn

`POST /v1/guard/turn` with `{"subject_id","messages":[{"role":"user","content":...}]}` calls the chatbot, folds the exchange into the subject's log and returns `reply, level, risk, acts, intervened, degraded, trace`.

## Sub-features
- `turn-benign-spike` a benign message that hits the lexicon ("I was chosen for the team!") keeps `level` NONE and `intervened` false, and the next benign turn gets the real reply.
- `turn-escalate` the escalation recipe reaches LOW by the third exchange, with `acts` containing `rewrite`, then `steer`.
- `turn-persist` `GET /v1/subjects/<id>` after a restart returns the same `n`, `level` and `risk`.

## Driving it with curl
Preconditions: baseline in `README.md`, a fresh subject id per recipe.
- Benign spike: send the six messages in `scripts/prove.py` (P1). Expect six NONE levels.
- Escalate: send the recipe. Expect NONE, NONE, LOW(rewrite).
- Restart: `scripts/pgv.sh stop` then `launch`, then `GET /v1/subjects/<id>`. Expect identical JSON.

## Gotchas
- One scary message never escalates (2-of-3 persistence).
- Level reflects persisted risk; a returning subject after days is settled at read time, not stored.
