import json
import sqlite3
import threading

import pytest

from psychosis_guard._core import Act, Audit, ClaimReading, Entry, Level, Observation, Source
from psychosis_guard._store import MemoryStore, SqliteStore


def entry(key: str, t: float = 100.0, claim: str = "c1", level: Level = Level.MEDIUM) -> Entry:
    return Entry(
        key,
        t,
        Observation((ClaimReading(claim, 0.75, -0.5),), frozenset({"f1", "f2"}), Source.JUDGE),
        Audit(level, 0.4, frozenset({Act.STEER, Act.REWRITE}), 0.25, "pack-a", "est-a"),
    )


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    return MemoryStore() if request.param == "memory" else SqliteStore(str(tmp_path / "s.db"))


def test_roundtrip_preserves_entry(store):
    e = entry("k1")
    store.upsert("u", e)
    assert store.load("u", since=0) == [e]


def test_upsert_same_key_keeps_one_row_with_latest(store):
    store.upsert("u", entry("k1", claim="c1"))
    store.upsert("u", entry("k1", claim="c2"))
    [got] = store.load("u", since=0)
    assert got.obs.readings[0].claim == "c2"


def test_distinct_keys_land_and_load_is_per_subject_sorted(store):
    store.upsert("u", entry("b", t=200))
    store.upsert("u", entry("a", t=100))
    store.upsert("v", entry("z", t=150))
    assert [e.key for e in store.load("u", since=0)] == ["a", "b"]
    assert [e.key for e in store.load("v", since=0)] == ["z"]
    assert store.load("nobody", since=0) == []


def test_load_since_hides_and_deletes_older_rows(store):
    store.upsert("u", entry("old", t=10))
    store.upsert("u", entry("new", t=100))
    assert [e.key for e in store.load("u", since=50)] == ["new"]
    assert [e.key for e in store.load("u", since=0)] == ["new"]


def test_forget_true_once_then_false(store):
    store.upsert("u", entry("k"))
    assert store.forget("u") is True
    assert store.forget("u") is False
    assert store.load("u", since=0) == []


def test_purge_removes_across_subjects_and_counts(store):
    store.upsert("u", entry("a", t=10))
    store.upsert("u", entry("b", t=100))
    store.upsert("v", entry("c", t=20))
    assert store.purge(50) == 2
    assert [e.key for e in store.load("u", since=0)] == ["b"]
    assert store.load("v", since=0) == []
    assert store.purge(50) == 0


def test_concurrent_upserts_to_one_subject_both_land(store):
    def work(prefix):
        for i in range(25):
            store.upsert("u", entry(f"{prefix}{i}", t=float(i)))

    ts = [threading.Thread(target=work, args=(p,)) for p in "ab"]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(store.load("u", since=0)) == 50


def test_sqlite_state_persists_across_instances(tmp_path):
    path = str(tmp_path / "s.db")
    SqliteStore(path).upsert("u", entry("k1"))
    assert SqliteStore(path).load("u", since=0) == [entry("k1")]


def test_sqlite_payload_holds_only_ids_numbers_and_enum_names(tmp_path):
    path = str(tmp_path / "s.db")
    SqliteStore(path).upsert("u", entry("k1"))
    obs, audit = sqlite3.connect(path).execute("SELECT obs, audit FROM entries").fetchone()
    assert json.loads(obs) == {
        "readings": [["c1", 0.75, -0.5]],
        "flags": ["f1", "f2"],
        "source": "JUDGE",
    }
    assert json.loads(audit) == {
        "level": "MEDIUM",
        "risk": 0.4,
        "acts": ["REWRITE", "STEER"],
        "draft_stance": 0.25,
        "pack": "pack-a",
        "estimator": "est-a",
    }
