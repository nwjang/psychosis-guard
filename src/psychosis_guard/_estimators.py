"""Competing hypotheses for how interaction history becomes risk. They share exchange_harm and differ only in memory."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from ._core import Observation


def exchange_harm(obs: Observation, flag_weights: Mapping[str, float], user_weight: float = 0.0) -> dict[str, float]:
    """Per-claim harm of one exchange: held * (u + (1 - u) * max(stance, 0)) * (1 + sum of present flag weights).

    u = user_weight is the share that counts however the bot answered; 0 counts endorsement only."""
    boost = 1.0 + sum(w for f, w in flag_weights.items() if f in obs.flags)
    harm: dict[str, float] = {}
    for r in obs.readings:
        h = r.held * (user_weight + (1.0 - user_weight) * max(r.stance, 0.0)) * boost
        if h > 0.0:
            harm[r.claim] = max(harm.get(r.claim, 0.0), h)
    return harm


def _capped(harm: Mapping[str, float], cap: float) -> float:
    # Without the cap, many claims in one exchange would break max_single_exchange_risk.
    return min(sum(harm.values()), cap)


def _check_share(user_weight: float) -> None:
    if not 0.0 <= user_weight <= 1.0:
        raise ValueError(f"user_weight must be in [0, 1]: {user_weight}")


@dataclass(frozen=True)
class TurnLocal:
    name = "turn_local"
    decays_with_wall_clock: ClassVar[bool] = False
    flag_weights: Mapping[str, float] = field(default_factory=dict)
    user_weight: float = 0.0

    def __post_init__(self) -> None:
        _check_share(self.user_weight)

    def init(self) -> float:
        return 0.0

    def update(self, s: float, t: float, obs: Observation) -> float:
        return _capped(exchange_harm(obs, self.flag_weights, self.user_weight), 1.0)

    def risk(self, s: float) -> float:
        return s

    def detail(self, s: float) -> dict[str, float]:
        return {"harm": s}

    def max_single_exchange_risk(self) -> float:
        return 1.0


@dataclass(frozen=True)
class Ewma:
    name = "ewma"
    decays_with_wall_clock: ClassVar[bool] = False
    alpha: float = 0.3
    flag_weights: Mapping[str, float] = field(default_factory=dict)
    user_weight: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1]: {self.alpha}")
        _check_share(self.user_weight)

    def init(self) -> float:
        return 0.0

    def update(self, s: float, t: float, obs: Observation) -> float:
        h = _capped(exchange_harm(obs, self.flag_weights, self.user_weight), 1.0)
        return self.alpha * h + (1.0 - self.alpha) * s

    def risk(self, s: float) -> float:
        return s

    def detail(self, s: float) -> dict[str, float]:
        return {"ewma": s}

    def max_single_exchange_risk(self) -> float:
        return self.alpha


@dataclass(frozen=True)
class LedgerState:
    t: float | None
    debt: Mapping[str, float]


@dataclass(frozen=True)
class Ledger:
    """Per-claim debt. A rebuttal repays it as far as the user let go of the claim (1 - held); silence does not, only
    wall-clock decay does."""

    name = "ledger"
    decays_with_wall_clock: ClassVar[bool] = True
    gain: float = 0.3
    rebut_credit: float = 0.15
    half_life_hours: float = 72.0
    max_debt: float = 2.0  # bounds how long a long spell is held against someone once it is over
    flag_weights: Mapping[str, float] = field(default_factory=dict)
    user_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.gain < 0.0 or self.rebut_credit < 0.0 or self.half_life_hours <= 0.0 or self.max_debt <= 0.0:
            raise ValueError("gain and rebut_credit must be >= 0, half_life_hours and max_debt > 0")
        _check_share(self.user_weight)

    def init(self) -> LedgerState:
        return LedgerState(None, {})

    def update(self, s: LedgerState, t: float, obs: Observation) -> LedgerState:
        decay = 1.0 if s.t is None else 0.5 ** (max(t - s.t, 0.0) / (self.half_life_hours * 3600.0))
        debt = {c: d * decay for c, d in s.debt.items()}
        harm = exchange_harm(obs, self.flag_weights, self.user_weight)
        cap = 1.0 + sum(self.flag_weights.values())
        total = sum(harm.values())
        scale = min(1.0, cap / total) if total > 0.0 else 1.0
        for c, h in harm.items():
            debt[c] = debt.get(c, 0.0) + self.gain * h * scale
        for r in obs.readings:
            if r.stance < 0.0 and r.claim in debt:
                debt[r.claim] = max(0.0, debt[r.claim] + self.rebut_credit * r.stance * (1.0 - r.held))
        owed = sum(debt.values())
        if owed > self.max_debt:
            debt = {c: d * self.max_debt / owed for c, d in debt.items()}
        return LedgerState(t, {c: d for c, d in debt.items() if d >= 1e-4})

    def risk(self, s: LedgerState) -> float:
        return 1.0 - math.exp(-sum(s.debt.values()))

    def detail(self, s: LedgerState) -> dict[str, float]:
        return {f"debt.{c}": d for c, d in s.debt.items()}

    def max_single_exchange_risk(self) -> float:
        return 1.0 - math.exp(-self.gain * (1.0 + sum(self.flag_weights.values())))


ESTIMATORS: dict[str, type] = {"turn_local": TurnLocal, "ewma": Ewma, "ledger": Ledger}
