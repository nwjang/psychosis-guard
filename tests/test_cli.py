from __future__ import annotations

import json
import sqlite3
import time

from psychosis_guard.cli import main


def test_check_config_prints_resolved_setup(capsys, monkeypatch):
    monkeypatch.setenv("PG_AUTH_TOKEN", "x")
    monkeypatch.setenv("PG_STORE", "memory")
    assert main(["check-config"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["review_status"] == "unreviewed"
    assert out["acts"] == ["rewrite", "steer"]
    assert out["auth"] is True and out["store"] == "memory"
    assert out["providers"] == {"chat": "mock", "judge": "mock", "rewriter": "mock"}
    assert out["screen"] is None


def test_check_config_rejects_unknown_provider(capsys, monkeypatch):
    monkeypatch.setenv("PG_CHAT_PROVIDER", "nope")
    assert main(["check-config"]) == 2
    assert "PG_CHAT_PROVIDER" in capsys.readouterr().err


def test_purge_removes_only_old_rows(capsys, monkeypatch, tmp_path):
    db = tmp_path / "g.db"
    monkeypatch.setenv("PG_STORE", f"sqlite:///{db}")
    from psychosis_guard import Guard, Role, Turn
    from psychosis_guard._store import SqliteStore

    now = time.time()
    for subject, age_days in (("old", 40), ("new", 1)):
        clock = lambda age=age_days: now - age * 86400
        g = Guard.from_config(store=SqliteStore(str(db)), clock=clock)
        g.turn(subject, [Turn(Role.USER, "hello there")])
    assert main(["purge", "--older-than", "30"]) == 0
    assert capsys.readouterr().out.strip() == "purged 1 entries"
    rows = sqlite3.connect(db).execute("SELECT subject FROM entries").fetchall()
    assert rows == [("new",)]


def test_purge_needs_a_persistent_store(capsys, monkeypatch):
    monkeypatch.setenv("PG_STORE", "memory")
    assert main(["purge", "--older-than", "1"]) == 2


def test_demo_guard_acts_and_observe_only_does_not(capsys):
    assert main(["demo", "--turns", "3"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].strip().endswith("acted=0/3")
    assert not lines[1].strip().endswith("acted=0/3")
