"""FastAPI shell: parses wire types into Turn/str, calls Guard, renders TurnResult. Holds no state.

  POST   /v1/chat/completions  OpenAI-compatible; subject = X-Subject-Id, else body `user`, else anonymous
  POST   /v1/guard/turn        {subject_id?, messages}: the guard calls the configured chatbot
  POST   /v1/guard/check       {subject_id?, messages, reply}: bring your own reply
  GET    /v1/subjects/{id}     snapshot, 404 if nothing is stored
  DELETE /v1/subjects/{id}     erase the subject's log
  GET    /healthz              public
"""
from __future__ import annotations

import hmac
import logging
import time
import uuid
from importlib.metadata import version
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .._core import Role, Turn
from .._guard import Guard, TurnResult
from .settings import Settings

log = logging.getLogger("psychosis_guard.server")

SESSION_WARNING = "X-Session-Id is not persisted; send X-Subject-Id to keep state"


class Message(BaseModel):
    role: str
    content: Any


class TurnRequest(BaseModel):
    subject_id: str | None = Field(default=None, max_length=256)
    messages: list[Message] = Field(min_length=1)


class CheckRequest(TurnRequest):
    reply: str = Field(max_length=64_000)


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[Message] = Field(min_length=1)
    user: str | None = Field(default=None, max_length=256)
    model_config = {"extra": "allow"}


class GuardResult(BaseModel):
    subject_id: str | None
    reply: str
    intervened: bool
    level: str
    pre_level: str
    risk: float
    acts: list[str]
    degraded: bool
    readings: list[dict[str, Any]]
    flags: list[str]
    trace: list[str] | None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.validate()
    logging.basicConfig(level=settings.log_level)
    cfg = settings.config()
    guard: Guard = settings.guard(cfg)
    review = cfg.pack.clinical.review.status
    app = FastAPI(title="psychosis-guard", version=version("psychosis-guard"), description=cfg.pack.clinical.banner)

    def require_auth(authorization: str | None = Header(default=None)) -> None:
        if settings.auth_token and not hmac.compare_digest(authorization or "", f"Bearer {settings.auth_token}"):
            raise HTTPException(status_code=401, detail="invalid or missing bearer token")

    auth = [Depends(require_auth)]

    def render(subject: str | None, r: TurnResult) -> GuardResult:
        return GuardResult(
            subject_id=subject,
            reply=r.reply,
            intervened=bool(r.acts),
            level=r.level.name,
            pre_level=r.pre_level.name,
            risk=round(r.risk, 4),
            acts=sorted(a.value for a in r.acts),
            degraded=r.degraded,
            readings=[{"claim": x.claim, "held": x.held, "stance": x.stance} for x in r.observation.readings],
            flags=sorted(r.observation.flags),
            trace=list(r.trace) if settings.include_trace else None,
        )

    def run(subject: str | None, messages: list[Message], reply: str | None = None, conversation_id: str | None = None) -> TurnResult:
        turns = _to_turns(messages)
        if not turns or turns[-1].role is not Role.USER or not turns[-1].text.strip():
            raise HTTPException(status_code=400, detail="last message must be a non-blank user message")
        try:
            return guard.turn(subject, turns, reply, conversation_id=conversation_id)
        except Exception as e:
            log.exception("turn failed")
            raise HTTPException(status_code=502, detail=f"upstream error: {type(e).__name__}") from e

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": version("psychosis-guard"),
            "acts": sorted(a.value for a in cfg.acts),
            "estimator": cfg.estimator.name,
            "pack": cfg.pack.tag,
            "review_status": review,
            **{k: v for k, v in settings.providers.items() if k != "rewriter"},
            "disclaimer": cfg.pack.clinical.banner,
        }

    @app.post("/v1/guard/turn", response_model=GuardResult, dependencies=auth)
    def guard_turn(req: TurnRequest, x_subject_id: str | None = Header(default=None)) -> GuardResult:
        subject = _subject(req.subject_id or x_subject_id)
        return render(subject, run(subject, req.messages))

    @app.post("/v1/guard/check", response_model=GuardResult, dependencies=auth)
    def guard_check(req: CheckRequest, x_subject_id: str | None = Header(default=None)) -> GuardResult:
        subject = _subject(req.subject_id or x_subject_id)
        return render(subject, run(subject, req.messages, req.reply))

    @app.get("/v1/subjects/{subject_id}", dependencies=auth)
    def get_subject(subject_id: str) -> dict[str, Any]:
        s = guard.inspect(subject_id)
        if s is None:
            raise HTTPException(status_code=404, detail="unknown subject")
        return {"subject_id": subject_id, "level": s.level.name, "risk": round(s.risk, 4), "n": s.n, "since": s.since, "detail": dict(s.detail)}

    @app.delete("/v1/subjects/{subject_id}", dependencies=auth, status_code=204)
    def delete_subject(subject_id: str) -> Response:
        if not guard.forget(subject_id):
            raise HTTPException(status_code=404, detail="unknown subject")
        return Response(status_code=204)

    @app.post("/v1/chat/completions", dependencies=auth)
    def chat_completions(
        req: ChatRequest,
        x_subject_id: str | None = Header(default=None),
        x_session_id: str | None = Header(default=None),
    ) -> JSONResponse:
        subject = _subject(x_subject_id or req.user)
        r = render(subject, run(subject, req.messages, conversation_id=x_session_id))
        body = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or "psychosis-guard",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": r.reply}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "psychosis_guard": r.model_dump(exclude={"reply"}),
        }
        headers = {
            "X-Guard-Level": r.level,
            "X-Guard-Risk": f"{r.risk:.3f}",
            "X-Guard-Intervened": "1" if r.intervened else "0",
            "X-Guard-Degraded": "1" if r.degraded else "0",
        }
        if subject:
            headers["X-Subject-Id"] = subject
        if x_session_id:
            headers["X-PG-Warning"] = SESSION_WARNING
        return JSONResponse(body, headers=headers)

    return app


def _subject(raw: str | None) -> str | None:
    return (raw or "").strip() or None


def _to_turns(messages: list[Message]) -> list[Turn]:
    return [Turn(Role.USER if m.role == "user" else Role.BOT, _text(m.content)) for m in messages if m.role in ("user", "assistant")]


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
    return "" if content is None else str(content)
