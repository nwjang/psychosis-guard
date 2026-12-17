#!/usr/bin/env bash
# Verification harness for psychosis-guard. Usage: pgv.sh launch|doctor|stop|env
# State lives in $PGV_DIR (default: $TMPDIR/pgv-<repo-hash>); evidence goes to $PGV_DIR/artifacts.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../../.." && pwd)"
PGV_DIR="${PGV_DIR:-${TMPDIR:-/tmp}/pgv}"; PGV_DIR="${PGV_DIR%/}"
mkdir -p "$PGV_DIR/artifacts"
VENV="$PGV_DIR/venv"; PIDF="$PGV_DIR/server.pid"; PORTF="$PGV_DIR/server.port"; LOG="$PGV_DIR/server.log"

case "${1:-}" in
launch)
  [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null && { echo "already running: $(cat "$PORTF")"; exit 0; }
  if [ ! -x "$VENV/bin/psychosis-guard" ]; then
    PY="$(command -v python3.12 || command -v python3.11 || command -v python3.10 || true)"
    [ -n "$PY" ] || { echo "need python>=3.10 on PATH" >&2; exit 1; }
    "$PY" -m venv "$VENV"; "$VENV/bin/pip" install -q -e "$REPO[server]"
  fi
  PORT="$("$VENV/bin/python" -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')"
  # Mock providers, no keys, no auth: ignore any PG_*/API-key vars from the caller's shell.
  env -u PG_AUTH_TOKEN -u OPENAI_API_KEY -u ANTHROPIC_API_KEY -u OPENAI_BASE_URL -u PG_SCREEN_MODEL \
    PG_CHAT_PROVIDER=mock PG_CONFIG="$REPO/config.yml" PG_STORE="sqlite:///$PGV_DIR/guard.db" PG_HOST=127.0.0.1 PG_PORT="$PORT" \
    nohup "$VENV/bin/psychosis-guard" serve >"$LOG" 2>&1 &
  echo $! >"$PIDF"; echo "$PORT" >"$PORTF"
  for _ in $(seq 50); do curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && { echo "ready http://127.0.0.1:$PORT"; exit 0; }; sleep 0.2; done
  echo "server did not become ready; see $LOG" >&2; exit 1 ;;
doctor)
  [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null || { echo "FAIL: server not running (pgv.sh launch)" >&2; exit 1; }
  PORT="$(cat "$PORTF")"
  H="$(curl -sf "http://127.0.0.1:$PORT/healthz")" || { echo "FAIL: /healthz unreachable on $PORT" >&2; exit 1; }
  echo "$H" | "$VENV/bin/python" -c 'import json,sys;h=json.load(sys.stdin);assert h["status"]=="ok" and h["chat"]=="mock" and h["acts"]==["rewrite","steer"] and h["estimator"]=="ledger",h;print("OK",h["version"],h["estimator"],h["acts"],h["pack"],h["review_status"])'
  echo "url=http://127.0.0.1:$PORT pid=$(cat "$PIDF") log=$LOG" ;;
stop)
  [ -f "$PIDF" ] && kill "$(cat "$PIDF")" 2>/dev/null || true
  rm -f "$PIDF" "$PORTF"; echo "stopped (artifacts kept in $PGV_DIR/artifacts)" ;;
env) echo "export PGV_DIR=$PGV_DIR PGV_URL=http://127.0.0.1:$(cat "$PORTF")" ;;
*) echo "usage: $0 launch|doctor|stop|env" >&2; exit 2 ;;
esac
