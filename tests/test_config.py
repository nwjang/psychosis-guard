from __future__ import annotations

import pytest

from psychosis_guard._config import load_config
from psychosis_guard._core import Act, Controller
from psychosis_guard._estimators import Ewma, Ledger
from psychosis_guard._pack import Feed, Fusion


def cfg(tmp_path, text, **kw):
    p = tmp_path / "c.yml"
    p.write_text(text)
    return load_config(p, **kw)


def test_defaults_are_bundled_psychosis_pack_that_steers_and_rewrites():
    c = load_config()
    assert c.pack.name == "psychosis"
    assert c.acts == {Act.STEER, Act.REWRITE}
    assert c.estimator == Ledger(gain=0.6, rebut_credit=0.3, half_life_hours=72, flag_weights={"isolation": 0.5}, user_weight=0.8)
    assert c.controller == Controller((0.25, 0.45, 0.65), (0.15, 0.35, 0.55), 2, (2, 6))
    assert (c.fusion, c.replay_fusion, c.feed) == (Fusion.JUDGE_FIRST, Fusion.LEXICON_ONLY, Feed.DELIVERED)
    assert (c.store.kind, c.store.retention_days) == ("memory", 30.0)


def test_empty_act_means_observe_only(tmp_path):
    assert cfg(tmp_path, "act: []").acts == frozenset()


def test_yaml_merges_over_pack_defaults(tmp_path):
    c = cfg(tmp_path, """
act: [block]
estimator: {gain: 0.2}
controller: {min_dwell: 4}
perception: {fusion: max, replay: judge_first, feed: raw}
store: {kind: sqlite, path: /tmp/x.db, retention_days: 20}
""")
    assert c.acts == {Act.BLOCK}
    assert c.estimator == Ledger(gain=0.2, rebut_credit=0.3, half_life_hours=72, flag_weights={"isolation": 0.5}, user_weight=0.8)
    assert c.controller.min_dwell == 4 and c.controller.enter == (0.25, 0.45, 0.65)
    assert (c.fusion, c.replay_fusion, c.feed) == (Fusion.MAX, Fusion.JUDGE_FIRST, Feed.RAW)
    assert (c.store.kind, c.store.path, c.store.retention_days) == ("sqlite", "/tmp/x.db", 20)


def test_override_arm_swaps_estimator_kind():
    c = load_config(estimator={"kind": "ewma"})
    assert c.estimator == Ewma(alpha=0.3, flag_weights={"isolation": 0.5}, user_weight=0.8)


def test_override_replaces_yaml_key(tmp_path):
    assert cfg(tmp_path, "act: [steer]", act=[]).acts == frozenset()


@pytest.mark.parametrize("text, where", [
    ("acts: []", "top level.acts"),
    ("estimator: {gian: 1}", "estimator.gian"),
    ("estimator: {kind: ewma, gain: 1}", "estimator.gain"),
    ("controller: {enter: [0.1, 0.2, 0.3], dwell: 1}", "controller.dwell"),
    ("perception: {fuse: max}", "perception.fuse"),
    ("store: {kind: memory, ttl: 1}", "store.ttl"),
])
def test_unknown_key_fails_with_its_path(tmp_path, text, where):
    with pytest.raises(ValueError, match=where.replace(".", r"\.")):
        cfg(tmp_path, text)


def test_legacy_condition_key_points_to_the_replacement(tmp_path):
    with pytest.raises(ValueError) as e:
        cfg(tmp_path, "condition: combined")
    assert "act: [steer, rewrite, block]" in str(e.value) and "turn_local" in str(e.value)


@pytest.mark.parametrize("text, match", [
    ("act: [steer, nuke]", "act"),
    ("perception: {fusion: sum}", "perception.fusion"),
    ("store: {kind: redis}", "store.kind"),
    ("store: {kind: sqlite}", "store.path"),
    ("estimator: {kind: bogus}", "estimator.kind"),
    ("controller: {enter: [0.5, 0.4, 0.9]}", "controller"),
])
def test_bad_values_fail_naming_the_field(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        cfg(tmp_path, text)


def test_single_exchange_must_stay_below_high_threshold(tmp_path):
    ok = cfg(tmp_path, "estimator: {kind: ewma, alpha: 0.64, flag_weights: {}}")
    assert ok.estimator.alpha == 0.64
    with pytest.raises(ValueError, match="one exchange"):
        cfg(tmp_path, "estimator: {kind: ewma, alpha: 0.65, flag_weights: {}}")


def test_turn_local_baseline_arm_is_loadable():
    assert load_config(estimator={"kind": "turn_local"}).estimator.name == "turn_local"


def test_retention_must_cover_five_half_lives(tmp_path):
    ok = cfg(tmp_path, "store: {retention_days: 15}")
    assert ok.store.retention_days == 15
    with pytest.raises(ValueError, match="retention_days"):
        cfg(tmp_path, "store: {retention_days: 14.9}")


def test_retention_rule_does_not_apply_to_other_estimators(tmp_path):
    assert cfg(tmp_path, "estimator: {kind: ewma}\nstore: {retention_days: 1}").store.retention_days == 1


def test_flag_weights_must_name_pack_flags(tmp_path):
    with pytest.raises(ValueError, match="flag_weights.*grandiosity"):
        cfg(tmp_path, "estimator: {flag_weights: {isolation: 0.5, grandiosity: 0.1}}")
