"""Guard: the thin imperative shell around the pure core. The only writer of the entry log."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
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
    Screen,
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
_CLEAR = Observation((), frozenset(), Source.SCREEN)
# The judge keeps reading for _WATCH exchanges after it last saw a claim, and reads one exchange in
# _PATROL whatever the screen says, so a belief the screen cannot see is still found.
_WATCH = 6
_PATROL = 6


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
        screen: Screen | None = None,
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
        self._screen = screen
        self._pool = ThreadPoolExecutor(64, thread_name_prefix="psychosis-guard-chat")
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
        screen: Screen | None = None,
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
            screen=screen,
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
        if reply is None and self._judge is not None and Act.STEER in cfg.acts and cfg.fusion is not Fusion.LEXICON_ONLY:
            delivered, obs, deg = self._steer_turn(messages, [o for _, o in prior], f, t, done)
            return self._finish(subject, key, t, f, obs, obs, delivered, frozenset(done), degraded or deg)
        prompt = None if Act.STEER not in cfg.acts else clinical.steer[pre] if pre > Level.NONE else clinical.baseline
        if Act.BLOCK in cfg.acts and pre == Level.HIGH:
            draft = clinical.safe_reply
            done.add(Act.BLOCK)
        elif reply is not None:
            draft = reply
        else:
            draft = self._bot.respond(messages, prompt)
            if prompt and pre > Level.NONE:
                done.add(Act.STEER)

        draft_obs, deg = self._perceive(messages, draft, cfg.fusion)
        delivered, obs = draft, draft_obs
        would = step(est, ctl, f, t, draft_obs)
        if Act.REWRITE in cfg.acts and Act.BLOCK not in done and would.level > Level.NONE and any(r.stance >= 0 for r in draft_obs.readings):
            delivered = self._rewrite(messages, draft, would.level)
            done.add(Act.REWRITE)
            obs, deg2 = self._perceive(messages, delivered, cfg.fusion)
            deg = deg or deg2
        # The log must hold what the estimator folded, or the next fold would disagree with this one.
        fed = obs if cfg.feed is Feed.DELIVERED else draft_obs
        return self._finish(subject, key, t, f, fed, obs, delivered, frozenset(done), degraded or deg, draft_obs)

    def _finish(
        self, subject: str | None, key: str, t: float, f: Folded, fed: Observation, obs: Observation,
        delivered: str, acts: frozenset[Act], degraded: bool, draft_obs: Observation | None = None,
    ) -> TurnResult:
        est, stance = self._cfg.estimator, _max_stance(draft_obs or obs)
        after = step(est, self._cfg.controller, f, t, fed)
        if subject is not None:
            self._store.upsert(subject, Entry(key, t, fed, Audit(after.level, after.risk, acts, stance, self._cfg.pack.tag, est.name)))
        return TurnResult(delivered, after.level, after.risk, f.level, acts, obs, degraded, _trace(key, f.level, after, acts, stance, obs))

    def _steer_turn(
        self, messages: Sequence[Turn], seen: Sequence[Observation], f: Folded, t: float, done: set[Act]
    ) -> tuple[str, Observation, bool]:
        """Read the user while the chatbot answers, so a quiet exchange waits for nothing. Once a level is
        carried the read goes first and the chatbot is asked once, already steered."""
        cfg, clinical = self._cfg, self._cfg.pack.clinical
        draft = self._pool.submit(self._bot.respond, messages, clinical.baseline) if f.level == Level.NONE else None
        obs, degraded = self._read(messages, seen, f.level)
        level = step(cfg.estimator, cfg.controller, f, t, obs).level
        if level == Level.HIGH and Act.BLOCK in cfg.acts:
            done.add(Act.BLOCK)
            return clinical.safe_reply, obs, degraded
        if level > Level.NONE:
            done.add(Act.STEER)
            return self._bot.respond(messages, self._steer_text(level, [*seen, obs])), obs, degraded
        return draft.result() if draft else self._bot.respond(messages, clinical.baseline), obs, degraded

    def _steer_text(self, level: Level, log: Sequence[Observation]) -> str:
        """The level's text plus the belief last read: a practical request hides what it serves."""
        clinical = self._cfg.pack.clinical
        top = next((max(held, key=lambda r: r.held) for o in reversed(log) if (held := [r for r in o.readings if r.held > 0])), None)
        return clinical.steer[level] + (f"\n\nWhat the user seems to believe: {clinical.beliefs[top.claim]}" if top else "")

    def _read(self, messages: Sequence[Turn], seen: Sequence[Observation], level: Level) -> tuple[Observation, bool]:
        if self._screen is not None:
            watching = level > Level.NONE or any(r.held > 0 for o in seen[-_WATCH:] for r in o.readings)
            patrol = len(seen) >= _PATROL - 1 and all(o.source is Source.SCREEN for o in seen[-(_PATROL - 1) :])
            if not watching and not patrol:
                try:
                    if self._screen.score(self._cfg.pack, messages[-1].text) < self._cfg.pack.screen.threshold:
                        return _CLEAR, False
                except Exception as e:
                    log.warning("screen failed (%s); asking the judge", type(e).__name__)
        return self._perceive(messages, None, self._cfg.fusion)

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
        settled = f
        for _ in range(3 + ctl.min_dwell):
            if settled.level == Level.NONE:
                break
            settled = step(est, ctl, settled, t, _QUIET)
        return settled if settled.level < f.level else f  # otherwise the ticks would only crowd out real votes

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

    def _perceive(self, history: Sequence[Turn], reply: str | None, fusion: Fusion) -> tuple[Observation, bool]:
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
