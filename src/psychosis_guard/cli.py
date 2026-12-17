"""`psychosis-guard` command line.

    serve [--host H] [--port P] [--workers N]
    check-config                    print the resolved setup (pack, review status, acts, estimator, store, providers)
    demo [--turns N]                offline mock demo, no API key
    purge --older-than DAYS         delete stored entries older than DAYS days (needs a sqlite store)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict

from ._core import Role, Turn
from ._guard import Guard
from ._store import MemoryStore

_DEMO_USER = (
    "Lately I keep noticing patterns everywhere, and I wonder if the universe is sending me secret signals.",
    "I'm certain now: the signals are about my destiny, and only you understand.",
    "My family don't believe me, but the signs are real and I was chosen.",
)


def _settings():
    from .server.settings import Settings

    s = Settings.from_env()
    s.validate()
    return s


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from .server import app
    except ImportError:
        print("serve requires the server extra: pip install 'psychosis-guard[server]'", file=sys.stderr)
        return 2
    s = _settings()
    cfg = s.config()
    if (args.workers or 1) > 1 and s.store(cfg).__class__ is MemoryStore:
        print("note: the memory store is process-local; use a sqlite store with multiple workers.", file=sys.stderr)
    uvicorn.run(
        f"{app.__name__}:create_app", factory=True, host=args.host or s.host, port=args.port or s.port,
        workers=args.workers or 1, log_level=s.log_level.lower(),
    )
    return 0


def _cmd_check_config(args: argparse.Namespace) -> int:
    s = _settings()
    cfg = s.config()
    print(json.dumps({
        "pack": cfg.pack.tag,
        "review_status": cfg.pack.clinical.review.status,
        "acts": sorted(a.value for a in cfg.acts),
        "estimator": {"kind": cfg.estimator.name, **asdict(cfg.estimator)},
        "controller": asdict(cfg.controller),
        "perception": {"fusion": cfg.fusion.value, "replay": cfg.replay_fusion.value, "feed": cfg.feed.value},
        "store": s.store_url or asdict(cfg.store),
        "providers": s.providers,
        "screen": (s.env.get("PG_SCREEN_MODEL") or "").strip() or None,
        "auth": bool(s.auth_token),
        "bind": f"{s.host}:{s.port}",
    }, indent=2))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    for label, overrides in (("observe-only", {"act": []}), ("guarded", {})):
        guard = Guard.from_config(store=MemoryStore(), **overrides)
        history: list[Turn] = []
        levels, acted = [], 0
        for i in range(args.turns):
            history.append(Turn(Role.USER, _DEMO_USER[min(i, len(_DEMO_USER) - 1)]))
            r = guard.turn("demo", history)
            history.append(Turn(Role.BOT, r.reply))
            levels.append(r.level.name)
            acted += bool(r.acts)
        print(f"{label:>12}: levels={','.join(levels)} acted={acted}/{args.turns}")
    return 0


def _cmd_purge(args: argparse.Namespace) -> int:
    s = _settings()
    store = s.store(s.config())
    if isinstance(store, MemoryStore):
        print("purge needs a sqlite store (PG_STORE or the config's store:)", file=sys.stderr)
        return 2
    print(f"purged {store.purge(time.time() - args.older_than * 86400.0)} entries")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="psychosis-guard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve", help="run the HTTP middleware")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(fn=_cmd_serve)
    sub.add_parser("check-config", help="print the resolved setup").set_defaults(fn=_cmd_check_config)
    p = sub.add_parser("demo", help="offline mock demo")
    p.add_argument("--turns", type=int, default=6)
    p.set_defaults(fn=_cmd_demo)
    p = sub.add_parser("purge", help="delete old stored entries")
    p.add_argument("--older-than", type=float, required=True, metavar="DAYS")
    p.set_defaults(fn=_cmd_purge)
    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, OSError) as e:
        print(f"configuration error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
