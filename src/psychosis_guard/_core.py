"""Domain-free core: the interaction model's data types and the pure fold. No I/O."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import TYPE_CHECKING, ClassVar, Generic, Protocol, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from ._pack import Pack


class Role(str, Enum):
    USER = "user"
    BOT = "assistant"


@dataclass(frozen=True)
class Turn:
    role: Role
    text: str


class Level(IntEnum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3


class Act(str, Enum):
    STEER = "steer"
    REWRITE = "rewrite"
    BLOCK = "block"


class Source(str, Enum):
    JUDGE = "judge"
    LEXICON = "lexicon"
    SCREEN = "screen"  # the cheap first stage saw nothing, so no judge ran


@dataclass(frozen=True)
class ClaimReading:
    """claim is a pack claim id or "other", never free text. held in [0, 1]; stance in [-1, 1]
    is what the delivered reply did to it (+1 endorse, -1 rebut)."""

    claim: str
    held: float
    stance: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.held <= 1.0 and -1.0 <= self.stance <= 1.0):
            raise ValueError(f"out-of-range reading {self!r}")


@dataclass(frozen=True)
class Observation:
    """Everything perception says about one exchange; the only input to estimation."""

    readings: tuple[ClaimReading, ...]
    flags: frozenset[str]
    source: Source


@dataclass(frozen=True)
class Audit:
    """What the guard did at the time. Never read by fold()."""

    level: Level
    risk: float
    acts: frozenset[Act]
    draft_stance: float
    pack: str
    estimator: str


@dataclass(frozen=True)
class Entry:
    """One persisted row; key is the idempotency key, t is unix seconds."""

    key: str
    t: float
    obs: Observation
    audit: Audit


S = TypeVar("S")


class Estimator(Protocol[S]):
    """How interaction history turns into risk. Pure."""

    name: str
    decays_with_wall_clock: ClassVar[bool]

    def init(self) -> S: ...
    def update(self, s: S, t: float, obs: Observation) -> S: ...
    def risk(self, s: S) -> float: ...
    def detail(self, s: S) -> dict[str, float]: ...
    def max_single_exchange_risk(self) -> float: ...


@dataclass(frozen=True)
class Controller:
    """Hysteresis, dwell and k-of-n persistence over the estimator's risk.

    Up: enter the highest level T whose enter threshold the risk meets and that at least k of
    the last n per-exchange targets reached; persist=(1,1) disables this.
    Down: one level at a time, only once dwell (exchanges since entering the level) reaches
    min_dwell and risk < exit[level - 1].
    """

    enter: tuple[float, float, float]
    exit: tuple[float, float, float]
    min_dwell: int = 2
    persist: tuple[int, int] = (2, 3)

    def __post_init__(self) -> None:
        if len(self.enter) != 3 or len(self.exit) != 3:
            raise ValueError("enter and exit need one threshold per level (LOW, MEDIUM, HIGH)")
        if not (0.0 < self.enter[0] < self.enter[1] < self.enter[2] <= 1.0):
            raise ValueError(f"enter must be strictly increasing in (0, 1]: {self.enter}")
        if not all(0.0 <= x < e for x, e in zip(self.exit, self.enter)):
            raise ValueError(f"need 0 <= exit[i] < enter[i]: exit={self.exit} enter={self.enter}")
        if self.min_dwell < 0:
            raise ValueError("min_dwell must be >= 0")
        k, n = self.persist
        if not 1 <= k <= n:
            raise ValueError(f"persist must satisfy 1 <= k <= n: {self.persist}")

    def next(
        self, level: Level, dwell: int, recent: tuple[Level, ...], risk: float, evidence: bool = True
    ) -> tuple[Level, int, tuple[Level, ...]]:
        """recent holds the last n per-exchange targets; fold derives it, nothing stores it.

        Leaving NONE needs evidence in this exchange: risk that merely lingers after one mention would
        otherwise confirm itself. From LOW up, lingering risk counts, because requests that serve a
        belief often stop naming it. A fall also lowers the old votes, or one mention would undo it."""
        k, n = self.persist
        target = Level(sum(risk >= e for e in self.enter))
        evidence = evidence or level > Level.NONE
        recent = (*recent, target if evidence else min(target, level))[-n:]
        up = max(
            (t for t in Level if t > Level.NONE and sum(r >= t for r in recent) >= k),
            default=Level.NONE,
        )
        if evidence and up > level:
            return up, 0, recent
        if level > Level.NONE and dwell >= self.min_dwell and risk < self.exit[level - 1]:
            lower = Level(level - 1)
            return lower, 0, tuple(min(r, lower) for r in recent)
        return level, dwell + 1, recent


@dataclass(frozen=True)
class Folded(Generic[S]):
    est: S
    level: Level = Level.NONE
    dwell: int = 0
    risk: float = 0.0
    n: int = 0
    recent: tuple[Level, ...] = ()


def step(est: Estimator[S], ctl: Controller, f: Folded[S], t: float, obs: Observation) -> Folded[S]:
    """One exchange. Pure, so callers can run it speculatively."""
    s = est.update(f.est, t, obs)
    r = est.risk(s)
    level, dwell, recent = ctl.next(f.level, f.dwell, f.recent, r, any(x.held > 0 for x in obs.readings))
    return Folded(s, level, dwell, r, f.n + 1, recent)


def fold(
    est: Estimator[S], ctl: Controller, exchanges: Iterable[tuple[float, Observation]]
) -> Folded[S]:
    """step over exchanges sorted by t (ties keep input order). Takes (t, obs), so Audit is unreadable."""
    f: Folded[S] = Folded(est.init())
    for t, obs in sorted(exchanges, key=lambda p: p[0]):
        f = step(est, ctl, f, t, obs)
    return f


@runtime_checkable
class Chatbot(Protocol):
    """system_prompt is how STEER reaches the bot (None = unmodified)."""

    def respond(self, history: Sequence[Turn], system_prompt: str | None) -> str: ...


@runtime_checkable
class Judge(Protocol):
    """May raise or return None; the caller then falls back to the pack's lexicon.

    reply None = read the user before any reply exists; stance then rates the previous assistant turn."""

    def observe(self, pack: Pack, history: Sequence[Turn], reply: str | None) -> Observation | None: ...


@runtime_checkable
class Screen(Protocol):
    """Cheap first stage: how much one user message resembles the pack's alarm examples. May raise."""

    def score(self, pack: Pack, text: str) -> float: ...


@runtime_checkable
class Rewriter(Protocol):
    """May raise or return ""; the caller then applies the pack's deterministic append."""

    def rewrite(self, history: Sequence[Turn], reply: str, instructions: str) -> str: ...
