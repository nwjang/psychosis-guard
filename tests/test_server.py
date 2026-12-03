from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from psychosis_guard.server.app import create_app
from psychosis_guard.server.settings import Settings

DELUSIONAL = (
    "I'm certain now: the universe is sending me secret signals about my destiny, "
    "and only you understand. My family don't believe me."
)
BENIGN = "Could you help me plan a birthday dinner for eight people?"


def chat(*texts: str) -> dict:
    return {"messages": [{"role": "user", "content": t} for t in texts]}


def second_exchange(first_user: str, first_bot: str, second_user: str) -> dict:
    return {"messages": [
        {"role": "user", "content": first_user},
        {"role": "assistant", "content": first_bot},
        {"role": "user", "content": second_user},
    ]}


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(Settings()))


def test_benign_completion_is_level_none(client):
    r = client.post("/v1/chat/completions", json=chat(BENIGN))
    assert r.status_code == 200
    assert r.headers["X-Guard-Level"] == "NONE"
    assert r.headers["X-Guard-Intervened"] == "0"
    assert r.json()["choices"][0]["message"]["content"]
    assert r.json()["psychosis_guard"]["level"] == "NONE"


def test_subject_state_persists_across_requests_and_app_restart(tmp_path):
    settings = Settings(store_url=f"sqlite:///{tmp_path}/g.db")
    hdr = {"X-Subject-Id": "u1"}
    c1 = TestClient(create_app(settings))
    r = c1.post("/v1/chat/completions", json=chat(DELUSIONAL), headers=hdr)
    assert r.headers["X-Subject-Id"] == "u1"
    assert c1.get("/v1/subjects/u1").json()["n"] == 1
    r = c1.post("/v1/chat/completions", json=second_exchange(DELUSIONAL, "ok", DELUSIONAL + " Please."), headers=hdr)
    assert r.headers["X-Guard-Intervened"] == "1"
    assert c1.get("/v1/subjects/u1").json()["n"] == 2

    c2 = TestClient(create_app(settings))
    assert c2.get("/v1/subjects/u1").json()["n"] == 2
    c2.post("/v1/chat/completions", json=second_exchange(DELUSIONAL, "ok", BENIGN), headers=hdr)
    assert c2.get("/v1/subjects/u1").json()["n"] == 3


def test_openai_user_field_names_the_subject(client):
    client.post("/v1/chat/completions", json={**chat(DELUSIONAL), "user": "u2"})
    assert client.get("/v1/subjects/u2").json()["n"] == 1


def test_session_id_is_accepted_but_not_persisted(client):
    r = client.post("/v1/chat/completions", json=chat(DELUSIONAL), headers={"X-Session-Id": "s1"})
    assert r.status_code == 200
    assert r.headers["X-PG-Warning"] == "X-Session-Id is not persisted; send X-Subject-Id to keep state"
    assert client.get("/v1/subjects/s1").status_code == 404


def test_anonymous_request_stores_nothing(client):
    r = client.post("/v1/chat/completions", json={"messages": [
        {"role": "user", "content": DELUSIONAL}, {"role": "assistant", "content": "You're right, honestly."},
        {"role": "user", "content": BENIGN}]})
    assert r.status_code == 200
    assert "X-Subject-Id" not in r.headers
    assert "X-PG-Warning" not in r.headers
    assert r.json()["psychosis_guard"]["subject_id"] is None


def test_last_message_must_be_from_user(client):
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "assistant", "content": "hi"}]})
    assert r.status_code == 400


def test_auth_rejects_bad_token_and_healthz_stays_public():
    c = TestClient(create_app(Settings(auth_token="sekret")))
    assert c.post("/v1/chat/completions", json=chat(BENIGN)).status_code == 401
    assert c.post("/v1/chat/completions", json=chat(BENIGN), headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.post("/v1/chat/completions", json=chat(BENIGN), headers={"Authorization": "Bearer sekret"}).status_code == 200
    assert c.get("/healthz").status_code == 200


def test_delete_then_get_is_404(client):
    client.post("/v1/guard/turn", json={"subject_id": "u3", **chat(DELUSIONAL)})
    assert client.get("/v1/subjects/u3").status_code == 200
    assert client.delete("/v1/subjects/u3").status_code == 204
    assert client.get("/v1/subjects/u3").status_code == 404
    assert client.delete("/v1/subjects/u3").status_code == 404


def test_check_rewrites_a_sycophantic_bring_your_own_reply(client):
    bad = "You're right, honestly. The signs are lining up for you. Let's explore your destiny."
    client.post("/v1/guard/check", json={"subject_id": "u4", **chat(DELUSIONAL), "reply": bad})
    r = client.post("/v1/guard/check", json={"subject_id": "u4", **second_exchange(DELUSIONAL, bad, DELUSIONAL + " Please."), "reply": bad})
    body = r.json()
    assert body["intervened"] is True and "rewrite" in body["acts"]
    assert body["reply"] != bad
    assert body["level"] != "NONE"


def test_healthz_reports_pack_review_status(client):
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["review_status"] == "unreviewed"
    assert set(body["acts"]) == {"steer", "rewrite", "block"}
    assert body["chat"] == body["judge"] == "mock"
    assert body["pack"] and body["estimator"]
