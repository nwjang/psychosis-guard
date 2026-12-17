---
name: verify-psychosis-guard
description: Launch the psychosis-guard 1.0 HTTP middleware (FastAPI, mock providers, sqlite store, no API key) and drive it with real requests to prove behavior. Use to confirm a change to the core, estimators, controller, pack, store or server works in the running app, not just pytest.
---

# Verify psychosis-guard

Primary surface is `psychosis-guard serve`. Read `features/README.md`, then run the proof.

## One command
`PGV_DIR=/tmp/pgv python3 scripts/prove.py` builds a venv (needs Python 3.10+), launches a real server on a free port, runs 11 checks, restarts the server to prove persistence, runs a second server on the same sqlite file, and prints PASS or FAIL per check. Exit 0 only if all pass. Evidence stays in `$PGV_DIR`.

## Pieces
- `scripts/pgv.sh launch|doctor|stop|env` starts one server (mock providers, `PG_STORE=sqlite:///$PGV_DIR/guard.db`, repo `config.yml`, no auth, 127.0.0.1). `doctor` is read-only: PID alive, `/healthz` ok, mock provider, ledger estimator, default acts.
- State is keyed by SUBJECT. Persisted only with `X-Subject-Id` (or body `subject_id`). `X-Session-Id` is accepted but not persisted and gets an `X-PG-Warning` header. No subject means anonymous and stateless.
- Identical requests share one idempotency key and overwrite each other on purpose. To prove accumulation, grow the message history each call.
- The mock judge is the pack's lexicon. A level change needs persistence (2 exchanges with evidence within 6), so never expect one scary message to escalate.
- Not provable offline: real LLM judge quality, Korean and implicit-delusion detection, clinical wording quality (pack status is `unreviewed`).

## Cleanup
`scripts/pgv.sh stop` kills only the PID it started and keeps `$PGV_DIR/artifacts` and the sqlite file. `rm -rf $PGV_DIR` removes evidence too; do that only when asked.
