import random

import pytest

from psychosis_guard._core import (
    ClaimReading,
    Controller,
    Folded,
    Level,
    Observation,
    Source,
    fold,
    step,
)


class Dial:
    """Test estimator: risk is whatever the observation's first reading holds."""

    name = "dial"

    def init(self):
        return 0.0

    def update(self, s, t, obs):
        return obs.readings[0].held

    def risk(self, s):
        return s

    def detail(self, s):
        return {"risk": s}

    def max_single_exchange_risk(self):
        return 1.0


def obs(risk):
    return Observation((ClaimReading("c", risk, 0.0),), frozenset(), Source.LEXICON)


def levels(ctl, risks, f=None):
    est, out = Dial(), []
    f = f or Folded(est.init())
    for i, r in enumerate(risks):
        f = step(est, ctl, f, float(i), obs(r))
        out.append(f.level)
    return out


CTL = {"enter": (0.3, 0.5, 0.7), "exit": (0.2, 0.4, 0.6)}
N, L, M, H = Level.NONE, Level.LOW, Level.MEDIUM, Level.HIGH


def test_single_spike_cannot_enter_but_two_consecutive_can():
    ctl = Controller(**CTL, persist=(2, 3))
    assert levels(ctl, [0.0, 0.0, 0.0, 0.8]) == [N, N, N, N]
    assert levels(ctl, [0.0, 0.0, 0.0, 0.8, 0.0, 0.0]) == [N] * 6
    assert levels(ctl, [0.0, 0.0, 0.0, 0.8, 0.8]) == [N, N, N, N, H]


def test_persist_enters_the_highest_level_reached_k_times():
    ctl = Controller(**CTL, persist=(2, 3))
    assert levels(ctl, [0.0, 0.8, 0.55]) == [N, N, M]


def test_level_drops_one_step_at_a_time_after_dwell():
    ctl = Controller(**CTL, min_dwell=2, persist=(1, 1))
    assert levels(ctl, [0.8] + [0.0] * 7) == [H, H, H, M, M, M, L, L]


def test_risk_not_below_exit_holds_level_past_dwell():
    ctl = Controller(**CTL, min_dwell=1, persist=(1, 1))
    assert levels(ctl, [0.8, 0.65, 0.65, 0.65, 0.65]) == [H] * 5
    assert levels(ctl, [0.8, 0.55, 0.55, 0.55]) == [H, H, M, M]


def test_dwell_blocks_an_early_drop_even_when_risk_is_zero():
    ctl = Controller(**CTL, min_dwell=3, persist=(1, 1))
    assert levels(ctl, [0.8, 0.0, 0.0, 0.0, 0.0]) == [H, H, H, H, M]


def test_risk_between_exit_and_enter_never_flips_the_level():
    ctl = Controller(**CTL, min_dwell=0, persist=(1, 1))
    band = [0.25, 0.28] * 10
    assert levels(ctl, band) == [N] * 20
    assert levels(ctl, [0.35] + band) == [L] * 21


def test_fold_is_order_independent_over_shuffled_input():
    ctl = Controller(**CTL, min_dwell=1, persist=(2, 3))
    risks = [0.0, 0.8, 0.9, 0.9, 0.1, 0.0, 0.0, 0.6, 0.7, 0.0, 0.0, 0.0]
    pairs = [(float(i), obs(r)) for i, r in enumerate(risks)]
    shuffled = pairs[:]
    random.Random(1).shuffle(shuffled)
    assert shuffled != pairs
    want = fold(Dial(), ctl, pairs)
    assert want.n == len(risks)
    assert fold(Dial(), ctl, shuffled) == want


def test_fold_ties_keep_input_order():
    ctl = Controller(**CTL, persist=(1, 1))
    assert fold(Dial(), ctl, [(1.0, obs(0.8)), (1.0, obs(0.0))]).risk == 0.0
    assert fold(Dial(), ctl, [(1.0, obs(0.0)), (1.0, obs(0.8))]).risk == 0.8


@pytest.mark.parametrize(
    "kw",
    [
        {"enter": (0.3, 0.3, 0.7)},
        {"enter": (0.5, 0.4, 0.7)},
        {"enter": (0.3, 0.5, 1.2)},
        {"exit": (0.3, 0.4, 0.6)},
        {"exit": (0.2, 0.4, -0.1)},
        {"min_dwell": -1},
        {"persist": (0, 3)},
        {"persist": (4, 3)},
    ],
)
def test_invalid_controller_params_raise(kw):
    with pytest.raises(ValueError):
        Controller(**{**CTL, **kw})
