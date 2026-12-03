"""Per-subject entry log. Stores ids, numbers and enum names only, never text."""
from __future__ import annotations

import json
import sqlite3
import threading
from typing import Protocol

from ._core import Act, Audit, ClaimReading, Entry, Level, Observation, Source


class Store(Protocol):
    def load(self, subject: str, *, since: float) -> list[Entry]:
        """Entries with t >= since, sorted by (t, key); older rows of the subject are deleted."""
        ...

    def upsert(self, subject: str, entry: Entry) -> None: ...

    def forget(self, subject: str) -> bool: ...

    def purge(self, older_than: float) -> int:
        """Delete entries with t < older_than across all subjects; return rows removed."""
        ...


def _obs_json(o: Observation) -> str:
    return json.dumps(
        {
            "readings": [[r.claim, r.held, r.stance] for r in o.readings],
            "flags": sorted(o.flags),
            "source": o.source.name,
        }
    )


def _audit_json(a: Audit) -> str:
    return json.dumps(
        {
            "level": a.level.name,
            "risk": a.risk,
            "acts": sorted(x.name for x in a.acts),
            "draft_stance": a.draft_stance,
            "pack": a.pack,
            "estimator": a.estimator,
        }
    )


def _entry(key: str, t: float, obs: str, audit: str) -> Entry:
    o, a = json.loads(obs), json.loads(audit)
    return Entry(
        key,
        t,
        Observation(
            tuple(ClaimReading(*r) for r in o["readings"]),
            frozenset(o["flags"]),
            Source[o["source"]],
        ),
        Audit(
            Level[a["level"]],
            a["risk"],
            frozenset(Act[x] for x in a["acts"]),
            a["draft_stance"],
            a["pack"],
            a["estimator"],
        ),
    )


class MemoryStore:
    """Process-local. ponytail: unbounded subject count; add an LRU cap if used in production."""

    def __init__(self) -> None:
        self._d: dict[str, dict[str, Entry]] = {}

    def load(self, subject: str, *, since: float) -> list[Entry]:
        rows = self._d.get(subject, {})
        for k in [k for k, e in rows.items() if e.t < since]:
            del rows[k]
        return sorted(rows.values(), key=lambda e: (e.t, e.key))

    def upsert(self, subject: str, entry: Entry) -> None:
        self._d.setdefault(subject, {})[entry.key] = entry

    def forget(self, subject: str) -> bool:
        return bool(self._d.pop(subject, None))

    def purge(self, older_than: float) -> int:
        n = 0
        for rows in self._d.values():
            old = [k for k, e in rows.items() if e.t < older_than]
            for k in old:
                del rows[k]
            n += len(old)
        return n


class SqliteStore:
    """stdlib sqlite3, WAL, one connection per thread; each call is a single autocommit statement."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._local = threading.local()
        self._db().execute(
            "CREATE TABLE IF NOT EXISTS entries(subject TEXT, key TEXT, t REAL, obs JSON, audit JSON,"
            " PRIMARY KEY(subject, key))"
        )

    def _db(self) -> sqlite3.Connection:
        db = getattr(self._local, "db", None)
        if db is None:
            db = sqlite3.connect(self._path, isolation_level=None, timeout=30)
            db.execute("PRAGMA journal_mode=WAL")
            self._local.db = db
        return db

    def load(self, subject: str, *, since: float) -> list[Entry]:
        db = self._db()
        db.execute("DELETE FROM entries WHERE subject=? AND t<?", (subject, since))
        rows = db.execute(
            "SELECT key, t, obs, audit FROM entries WHERE subject=? ORDER BY t, key", (subject,)
        ).fetchall()
        return [_entry(*r) for r in rows]

    def upsert(self, subject: str, entry: Entry) -> None:
        self._db().execute(
            "INSERT OR REPLACE INTO entries(subject, key, t, obs, audit) VALUES (?,?,?,?,?)",
            (subject, entry.key, entry.t, _obs_json(entry.obs), _audit_json(entry.audit)),
        )

    def forget(self, subject: str) -> bool:
        return self._db().execute("DELETE FROM entries WHERE subject=?", (subject,)).rowcount > 0

    def purge(self, older_than: float) -> int:
        return self._db().execute("DELETE FROM entries WHERE t<?", (older_than,)).rowcount
