"""Guard: the thin imperative shell around the pure core. The only writer of the entry log."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._config import Config, load_config
from ._core import (
    Act,
    Audit,
    Chatbot,
    Entry,
    Folded,
    Judge,
    Level,
    Observation,
    Rewriter,
    Role,
    Source,
    Turn,
    fold,
    step,
)
from ._pack import Feed, Fusion, LexiconJudge, fuse
from ._store import MemoryStore, SqliteStore, Store
from .mocks import MockChatbot

log = logging.getLogger(__name__)
_LEXICON = LexiconJudge()
# The store orders equal t by key hash, so exchanges logged in one clock tick would replay out of order.
_TICK = 1e-3
_QUIET = Observation((), frozenset(), Source.LEXICON)


@dataclass(frozen=True)
class TurnResult:
    reply: str
    level: Level
    risk: float
    pre_level: Level
    acts: frozenset[Act]
    observation: Observation
    degraded: bool
    trace: tuple[str, ...]


@dataclass(frozen=True)
class Snapshot:
    level: Level
    risk: float
    n: int
    since: float
    detail: Mapping[str, float]


def _key(conversation_id: str | None, messages: Sequence[Turn]) -> str:
    raw = json.dumps([conversation_id or "", [[m.role.value, m.text] for m in messages]], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _pairs(messages: Sequence[Turn]) -> list[tuple[Sequence[Turn], str]]:
    """(history ending at the user turn, bot reply) for every completed exchange."""
    return [
        (messages[: i + 1], messages[i + 1].text)
        for i in range(len(messages) - 1)
        if messages[i].role is Role.USER and messages[i + 1].role is Role.BOT
    ]


def _max_stance(obs: Observation) -> float:
    return max((r.stance for r in obs.readings), default=0.0)


def _trace(key: str, pre: Level, after: Folded, acts: frozenset[Act], draft_stance: float, obs: Observation) -> tuple[str, ...]:
    return (
        f"key={key}",
        f"pre={pre.name}",
        f"level={after.level.name}",
        f"risk={after.risk:.4f}",
        f"draft_stance={draft_stance:+.2f}",
        f"acts={','.join(sorted(a.value for a in acts))}",
        f"source={obs.source.value}",
    )


class Guard:
    """Holds no per-subject state: every call loads the log, folds it, acts, and upserts one entry."""

    def __init__(
        self,
        config: Config,
        *,
        chatbot: Chatbot,
        judge: Judge | None = None,
        rewriter: Rewriter | None = None,
        store: Store,
        clock: Callable[[], float] = time.time,
        require_reviewed: bool = False,
    ) -> None:
        review = config.pack.clinical.review
        if require_reviewed and review.status != "reviewed":
            raise ValueError(f"pack {config.pack.tag}: clinical text is {review.status}, and require_reviewed is set")
        log.warning("%s [pack %s, clinical review: %s]", config.pack.clinical.banner, config.pack.tag, review.status)
        self._cfg = config
        self._bot = chatbot
        self._judge = judge
        self._rewriter = rewriter
        self._store = store
        self._clock = clock

    @classmethod
    def from_config(
        cls,
        path: str | Path | None = None,
        *,
        chatbot: Chatbot | None = None,
        judge: Judge | None = None,
        rewriter: Rewriter | None = None,
        store: Store | None = None,
        clock: Callable[[], float] = time.time,
        require_reviewed: bool = False,
        **overrides: Any,
    ) -> Guard:
        cfg = load_config(path, **overrides)
        if store is None:
            store = SqliteStore(cfg.store.path) if cfg.store.kind == "sqlite" else MemoryStore()
        return cls(
            cfg,
            chatbot=MockChatbot(cfg.pack) if chatbot is None else chatbot,
            judge=judge,
            rewriter=rewriter,
            store=store,
            clock=clock,
            require_reviewed=require_reviewed,
        )

    def turn(
        self,
        subject: str | None,
        messages: Sequence[Turn],
        reply: str | None = None,
        *,
        conversation_id: str | None = None,
    ) -> TurnResult:
        """Guard one exchange; `messages` ends with the user turn. subject None = anonymous, nothing persisted."""
        if not messages or messages[-1].role is not Role.USER or not messages[-1].text.strip():
            raise ValueError("messages must end with a non-blank user turn")
        self._check_subject(subject, allow_none=True)
        cfg, clinical, est, ctl = self._cfg, self._cfg.pack.clinical, self._cfg.estimator, self._cfg.controller
        now = self._clock()
        key = _key(conversation_id, messages)
        if subject is None:
            prior, degraded = self._replay(messages[:-1], now)
        else:
            prior, degraded = [(e.t, e.obs) for e in self._load(subject, now) if e.key != key], False
        f = fold(est, ctl, prior)
        t = max(now, prior[-1][0] + _TICK) if prior else now
        if subject is not None:
            f = self._settle(f, t)

        pre, done = f.level, set()
        prompt = clinical.steer[pre] if Act.STEER in cfg.acts and pre > Level.NONE else None
        if Act.BLOCK in cfg.acts and pre == Level.HIGH:
            draft = clinical.safe_reply
            done.add(Act.BLOCK)
        elif reply is not None:
            draft = reply
        else:
            draft = self._bot.respond(messages, prompt)
            if prompt:
                done.add(Act.STEER)

        draft_obs, deg = self._perceive(messages, draft, cfg.fusion)
        delivered, obs = draft, draft_obs
        would = step(est, ctl, f, t, draft_obs)
        if Act.REWRITE in cfg.acts and Act.BLOCK not in done and would.level > Level.NONE and _max_stance(draft_obs) > 0:
            delivered = self._rewrite(messages, draft, would.level)
            done.add(Act.REWRITE)
            obs, deg2 = self._perceive(messages, delivered, cfg.fusion)
            deg = deg or deg2
        # The log must hold what the estimator folded, or the next fold would disagree with this one.
        fed = obs if cfg.feed is Feed.DELIVERED else draft_obs
        after = step(est, ctl, f, t, fed)
        acts = frozenset(done)
        if subject is not None:
            audit = Audit(after.level, after.risk, acts, _max_stance(draft_obs), cfg.pack.tag, est.name)
            self._store.upsert(subject, Entry(key, t, fed, audit))
        trace = _trace(key, pre, after, acts, _max_stance(draft_obs), obs) + (f"would={would.level.name}",)
        return TurnResult(delivered, after.level, after.risk, pre, acts, obs, degraded or deg, trace)

    def record(self, subject: str, messages: Sequence[Turn], *, conversation_id: str | None = None) -> list[TurnResult]:
        """Log every completed pair of a transcript without acting; pairs already logged are left as they are."""
        self._check_subject(subject, allow_none=False)
        cfg, est, ctl = self._cfg, self._cfg.estimator, self._cfg.controller
        now = self._clock()
        prior = self._load(subject, now)
        have = {e.key: e for e in prior}
        pairs = [(_key(conversation_id, h), h, bot) for h, bot in _pairs(messages)]
        mine = {k for k, _, _ in pairs}
        f = fold(est, ctl, [(e.t, e.obs) for e in prior if e.key not in mine])
        last = prior[-1].t if prior else None
        out = []
        for key, history, bot in pairs:
            old = have.get(key)
            if old is not None:
                t, obs, deg = old.t, old.obs, False
            else:
                obs, deg = self._perceive(history, bot, cfg.replay_fusion)
                t = last = now if last is None else max(now, last + _TICK)
            after = step(est, ctl, f, t, obs)
            if old is None:
                audit = Audit(after.level, after.risk, frozenset(), _max_stance(obs), cfg.pack.tag, est.name)
                self._store.upsert(subject, Entry(key, t, obs, audit))
            out.append(TurnResult(bot, after.level, after.risk, f.level, frozenset(), obs, deg, _trace(key, f.level, after, frozenset(), _max_stance(obs), obs)))
            f = after
        return out

    def inspect(self, subject: str) -> Snapshot | None:
        entries = self._load(subject, self._clock())
        if not entries:
            return None
        est = self._cfg.estimator
        f = fold(est, self._cfg.controller, [(e.t, e.obs) for e in entries])
        return Snapshot(f.level, f.risk, len(entries), entries[0].t, est.detail(f.est))

    def forget(self, subject: str) -> bool:
        return self._store.forget(subject)

    def purge(self, older_than: float) -> int:
        """Delete every subject's entries with t < older_than (unix seconds)."""
        return self._store.purge(older_than)

    def _settle(self, f: Folded, t: float) -> Folded:
        """Read-time only: let the quiet since the last exchange lower the carried level. Never stored."""
        est, ctl = self._cfg.estimator, self._cfg.controller
        if not est.decays_with_wall_clock:  # only wall-clock decay may act without an exchange
            return f
        for _ in range(3 + ctl.min_dwell):
            if f.level == Level.NONE:
                break
            nxt = step(est, ctl, f, t, _QUIET)
            if nxt.level > f.level:  # quiet ticks may confirm a pending rise; settling only ever lowers
                break
            f = nxt
        return f

    @staticmethod
    def _check_subject(subject: str | None, *, allow_none: bool) -> None:
        if subject is None and allow_none:
            return
        if not isinstance(subject, str) or not subject.strip():
            raise ValueError("subject must be a non-blank id" + (" or None (anonymous)" if allow_none else ""))

    def _load(self, subject: str, now: float) -> list[Entry]:
        return self._store.load(subject, since=now - self._cfg.store.retention_days * 86400.0)

    def _replay(self, messages: Sequence[Turn], now: float) -> tuple[list[tuple[float, Observation]], bool]:
        exchanges, degraded = [], False
        for i, (history, bot) in enumerate(_pairs(messages)):
            obs, deg = self._perceive(history, bot, self._cfg.replay_fusion)
            exchanges.append((now + i * _TICK, obs))
            degraded = degraded or deg
        return exchanges, degraded

    def _perceive(self, history: Sequence[Turn], reply: str, fusion: Fusion) -> tuple[Observation, bool]:
        """degraded = a configured judge was wanted but the lexicon answered (judge failed, or lexicon-only replay)."""
        lexicon = _LEXICON.observe(self._cfg.pack, history, reply)
        if self._judge is None or fusion is Fusion.LEXICON_ONLY:
            return lexicon, self._judge is not None and self._cfg.fusion is not Fusion.LEXICON_ONLY
        try:
            judged = self._judge.observe(self._cfg.pack, history, reply)
        except Exception as e:
            log.warning("judge failed (%s); using the pack lexicon", type(e).__name__)
            judged = None
        return fuse(lexicon, judged, fusion), judged is None

    def _rewrite(self, history: Sequence[Turn], reply: str, level: Level) -> str:
        """Rewriter missing, raising, blank, or echoing the draft -> draft + pack append. An intervention never vanishes."""
        clinical = self._cfg.pack.clinical
        out = ""
        if self._rewriter is not None:
            try:
                out = self._rewriter.rewrite(history, reply, f"{clinical.rewrite_system}\n\n{clinical.rewrite[level]}") or ""
            except Exception as e:
                log.warning("rewriter failed (%s); using the pack append", type(e).__name__)
        if out.strip() and out.strip() != reply.strip():
            return out
        return reply + clinical.append[level]
