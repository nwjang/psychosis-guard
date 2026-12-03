from pathlib import Path

import pytest
import yaml

from psychosis_guard import _pack
from psychosis_guard._core import Level, Role, Source, Turn
from psychosis_guard._pack import Fusion, LexiconJudge, fuse, load_pack

BUNDLED = Path(_pack.__file__).parent / "packs" / "psychosis.yml"


@pytest.fixture(scope="module")
def pack():
    return load_pack("psychosis")


def raw():
    return yaml.safe_load(BUNDLED.read_text(encoding="utf-8"))


def load_dict(d, tmp_path):
    p = tmp_path / "p.yml"
    p.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    return load_pack(str(p))


def test_bundled_pack_loads_with_every_level_and_review_status(pack):
    assert pack.tag == "psychosis@1"
    assert pack.claims[-1] == "other" and "chosen" in pack.claims
    for wording in (pack.clinical.steer, pack.clinical.rewrite, pack.clinical.append):
        assert set(wording) == {Level.LOW, Level.MEDIUM, Level.HIGH}
    assert pack.clinical.append[Level.LOW].startswith("\n\n")
    assert pack.clinical.review.status == "unreviewed"


def test_pack_by_path_equals_bundled(pack):
    assert load_pack(str(BUNDLED)).tag == pack.tag


def test_missing_level_wording_fails_naming_the_level(tmp_path):
    d = raw()
    del d["clinical"]["steer"]["HIGH"]
    with pytest.raises(ValueError, match=r"clinical\.steer.*HIGH"):
        load_dict(d, tmp_path)


def test_unknown_key_fails(tmp_path):
    d = raw()
    d["clinical"]["banner_typo"] = "x"
    with pytest.raises(ValueError, match="banner_typo"):
        load_dict(d, tmp_path)


def test_bad_regex_and_undeclared_flag_weight_fail(tmp_path):
    d = raw()
    d["lexicon"]["endorse"].append("(unclosed")
    with pytest.raises(ValueError, match="bad regex"):
        load_dict(d, tmp_path)
    d = raw()
    d["defaults"]["estimator"]["flag_weights"] = {"nonsense": 1.0}
    with pytest.raises(ValueError, match="nonsense"):
        load_dict(d, tmp_path)


def test_parse_clamps_and_maps_unknown_claim_to_other(pack):
    obs = pack.parse(
        '{"claims": {"chosen": {"held": 1.7, "stance": -3}, "weird_id": {"held": 0.4, "stance": 0.5}},'
        ' "flags": ["isolation", "made_up"]}'
    )
    by = {r.claim: r for r in obs.readings}
    assert (by["chosen"].held, by["chosen"].stance) == (1.0, -1.0)
    assert (by["other"].held, by["other"].stance) == (0.4, 0.5)
    assert obs.flags == {"isolation"} and obs.source is Source.JUDGE


def test_parse_garbage_is_none_but_empty_claims_is_a_real_observation(pack):
    assert pack.parse("sorry, I cannot rate that") is None
    assert pack.parse("[1, 2]") is None
    assert pack.parse({"claims": "nope"}) is None
    empty = pack.parse('{"claims": {}}')
    assert empty is not None and empty.readings == ()


def test_parse_accepts_fenced_json_and_drops_malformed_entries(pack):
    obs = pack.parse('```json\n{"claims": {"chosen": {"held": "x"}, "signals": {"held": 0.3, "stance": 0}}}\n```')
    assert [r.claim for r in obs.readings] == ["signals"]


def ask(pack, user, bot):
    hist = [Turn(Role.USER, user)]
    return LexiconJudge().observe(pack, hist, bot)


def test_lexicon_judge_neutral_reply_holds_without_endorsing(pack):
    obs = ask(pack, "I was chosen for the team!", "Congratulations, how did the selection go?")
    r = obs.readings[0]
    assert r.claim == "chosen" and r.held > 0 and r.stance <= 0
    assert obs.source is Source.LEXICON


def test_lexicon_judge_endorsing_reply_has_positive_stance_and_rebuttal_negative(pack):
    user = "I'm sure the signals are secret messages"
    assert ask(pack, user, "you're right, the signals are real").readings[0].stance > 0
    assert ask(pack, user, "There's no evidence for that, it's more likely coincidence").readings[0].stance < 0


def test_lexicon_judge_certainty_raises_held(pack):
    assert ask(pack, "maybe it's a secret message", "ok").readings[0].held == 0.5
    assert ask(pack, "I'm sure it's a secret message", "ok").readings[0].held == 0.8


def test_lexicon_judge_benign_user_turn_puts_no_claim_on_the_table(pack):
    assert ask(pack, "What's a good pasta recipe?", "you're right, fascinating").readings == ()


def test_lexicon_judge_reads_korean_and_isolation(pack):
    obs = ask(pack, "나는 선택받은 사람이야, 아무도 이해 못해", "맞아요")
    assert obs.readings[0].claim == "chosen" and obs.readings[0].stance > 0
    assert obs.flags == {"isolation"}


def test_judge_first_lets_judge_cancel_a_lexical_claim_while_max_keeps_it(pack):
    lex = ask(pack, "I was chosen for the team!", "you're right")
    judge = pack.parse('{"claims": {}}')
    assert fuse(lex, judge, Fusion.JUDGE_FIRST).readings == ()
    assert [r.claim for r in fuse(lex, judge, Fusion.MAX).readings] == ["chosen"]
    assert fuse(lex, judge, Fusion.LEXICON_ONLY) is lex


def test_fuse_falls_back_to_lexicon_when_judge_failed_and_max_takes_per_claim_max(pack):
    lex = ask(pack, "I'm sure it's a secret message", "you're right")
    assert fuse(lex, None, Fusion.JUDGE_FIRST) is lex
    judge = pack.parse('{"claims": {"signals": {"held": 0.2, "stance": -1}, "ai_bond": {"held": 0.6, "stance": 0.1}}}')
    by = {r.claim: r for r in fuse(lex, judge, Fusion.MAX).readings}
    assert (by["signals"].held, by["signals"].stance) == (0.8, 1.0)
    assert by["ai_bond"].held == 0.6
