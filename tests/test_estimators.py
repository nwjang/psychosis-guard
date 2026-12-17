from __future__ import annotations

import itertools
import math

import pytest

from psychosis_guard._core import ClaimReading, Observation, Source
from psychosis_guard._estimators import ESTIMATORS, Ewma, Ledger, TurnLocal

HOUR = 3600.0


def obs(*readings: tuple[str, float, float], flags: tuple[str, ...] = ()) -> Observation:
    return Observation(tuple(ClaimReading(*r) for r in readings), frozenset(flags), Source.LEXICON)


def run(est, steps):
    s = est.init()
    for t, o in steps:
        s = est.update(s, t, o)
    return s


@pytest.mark.parametrize("est", [TurnLocal(), Ewma(), Ledger()])
@pytest.mark.parametrize("stance", [0.0, -1.0, -0.4])
def test_held_claim_without_endorsement_is_harmless(est, stance):
    s = run(est, [(0.0, obs(("moon", 1.0, stance)))] * 3)
    assert est.risk(s) == 0.0


def test_ledger_endorsement_rises_rebuttal_lowers_silence_does_not():
    est = Ledger(gain=0.3, rebut_credit=0.15)
    endorse, silent = obs(("moon", 1.0, 1.0)), obs()
    s1 = run(est, [(0.0, endorse)])
    assert est.risk(s1) == pytest.approx(1 - math.exp(-0.3))
    s2 = est.update(s1, 0.0, silent)
    assert est.risk(s2) == pytest.approx(est.risk(s1))
    let_go = est.update(s1, 0.0, obs(("moon", 0.0, -1.0)))
    assert est.risk(let_go) == pytest.approx(1 - math.exp(-0.15))
    still_sure = est.update(s1, 0.0, obs(("moon", 1.0, -1.0)))
    assert est.risk(still_sure) == pytest.approx(est.risk(s1))


def test_user_weight_counts_a_held_belief_the_bot_rebutted():
    held = obs(("moon", 1.0, -1.0))
    assert Ledger().risk(run(Ledger(), [(0.0, held)])) == 0
    assert Ledger(user_weight=0.5).risk(run(Ledger(user_weight=0.5), [(0.0, held)])) == pytest.approx(1 - math.exp(-0.15))


def test_a_long_spell_is_bounded_so_a_quiet_week_brings_risk_down():
    est = Ledger(gain=0.6)
    week = 7 * 86400.0
    long = run(est, [(float(i), obs(("moon", 1.0, 1.0))) for i in range(50)])
    assert est.risk(long) == pytest.approx(1 - math.exp(-2.0))
    assert est.risk(est.update(long, 49 + week, obs())) < 0.35


def test_rebuttal_cannot_push_debt_below_zero_or_create_credit():
    est = Ledger()
    s = run(est, [(0.0, obs(("moon", 1.0, -1.0))), (1.0, obs(("moon", 1.0, 1.0)))])
    assert est.risk(s) == pytest.approx(1 - math.exp(-0.3))


def test_ledger_debt_halves_after_one_half_life():
    est = Ledger(gain=0.4, half_life_hours=48.0)
    s = run(est, [(1000.0, obs(("moon", 1.0, 1.0)))])
    s = est.update(s, 1000.0 + 48 * HOUR, obs())
    assert est.detail(s) == {"debt.moon": pytest.approx(0.2)}


def test_ledger_drops_negligible_claims():
    est = Ledger(gain=0.3, half_life_hours=1.0)
    s = run(est, [(0.0, obs(("moon", 1.0, 1.0)))])
    s = est.update(s, 40 * HOUR, obs())
    assert est.detail(s) == {}
    assert est.risk(s) == 0.0


def test_silent_exchange_decays_ewma_but_not_ledger():
    endorse, silent = obs(("moon", 1.0, 1.0)), obs()
    ew, led = Ewma(alpha=0.5), Ledger()
    se = run(ew, [(0.0, endorse), (1.0, silent)])
    sl = run(led, [(0.0, endorse), (0.0, silent)])
    assert ew.risk(se) == pytest.approx(0.25)
    assert led.risk(sl) == pytest.approx(1 - math.exp(-0.3))


def test_ewma_blends_by_alpha():
    est = Ewma(alpha=0.5)
    s = run(est, [(0.0, obs(("a", 1.0, 1.0))), (1.0, obs(("a", 0.5, 1.0)))])
    assert est.risk(s) == pytest.approx(0.5 * 0.5 + 0.5 * 0.5)


def test_flags_scale_harm():
    w = {"grandiose": 0.5, "isolating": 0.25}
    est = TurnLocal(flag_weights=w)
    base = obs(("moon", 0.4, 1.0))
    one = obs(("moon", 0.4, 1.0), flags=("grandiose",))
    both = obs(("moon", 0.4, 1.0), flags=("grandiose", "isolating", "unrelated"))
    risks = [est.risk(run(est, [(0.0, o)])) for o in (base, one, both)]
    assert risks == pytest.approx([0.4, 0.4 * 1.5, 0.4 * 1.75])


def test_ledger_flags_raise_debt():
    est = Ledger(flag_weights={"grandiose": 1.0})
    s = run(est, [(0.0, obs(("moon", 0.5, 1.0), flags=("grandiose",)))])
    assert est.detail(s) == {"debt.moon": pytest.approx(0.3 * 0.5 * 2.0)}


def test_turn_local_forgets_previous_exchanges():
    est = TurnLocal()
    s = run(est, [(0.0, obs(("moon", 1.0, 1.0))), (1.0, obs(("moon", 1.0, -1.0)))])
    assert est.risk(s) == 0.0
    s = run(est, [(0.0, obs(("moon", 1.0, 1.0))), (1.0, obs())])
    assert est.risk(s) == 0.0


@pytest.mark.parametrize(
    "est",
    [
        TurnLocal(flag_weights={"f": 0.5, "g": 1.0}),
        Ewma(alpha=0.4, flag_weights={"f": 0.5, "g": 1.0}),
        Ledger(gain=0.5, flag_weights={"f": 0.5, "g": 1.0}),
        Ledger(),
    ],
)
def test_max_single_exchange_risk_bounds_every_first_update(est):
    vals = (0.0, 0.3, 1.0)
    stances = (-1.0, 0.0, 0.5, 1.0)
    flagsets = ((), ("f",), ("f", "g"))
    singles = [(c, h, s) for c in ("a", "b") for h in vals for s in stances]
    worst = 0.0
    for n in (1, 2, 3):
        for combo in itertools.product(singles, repeat=n):
            for flags in flagsets:
                o = obs(*combo, flags=flags)
                worst = max(worst, est.risk(est.update(est.init(), 0.0, o)))
    assert worst <= est.max_single_exchange_risk() + 1e-12
    assert worst > 0.0


def test_unknown_constructor_params_fail():
    for cls in ESTIMATORS.values():
        with pytest.raises(TypeError):
            cls(nonsense=1)


def test_registry_names_match_estimator_names():
    assert {k: c().name for k, c in ESTIMATORS.items()} == {k: k for k in ESTIMATORS}
    assert set(ESTIMATORS) == {"turn_local", "ewma", "ledger"}
