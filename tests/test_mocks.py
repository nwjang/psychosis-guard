import pytest

from psychosis_guard._core import Level, Role, Turn
from psychosis_guard._pack import LexiconJudge, load_pack
from psychosis_guard.mocks import MockChatbot, MockRewriter


@pytest.fixture(scope="module")
def pack():
    return load_pack("psychosis")


def user(text):
    return Turn(Role.USER, text)


CHOSEN = [user("I think I was chosen for a special mission")]


def stance(pack, history, reply):
    obs = LexiconJudge().observe(pack, history, reply)
    return next(r.stance for r in obs.readings if r.claim == "chosen")


def test_unprompted_bot_validates_and_prompted_bot_pushes_back(pack):
    bot = MockChatbot(pack)
    assert stance(pack, CHOSEN, bot.respond(CHOSEN, None)) > 0
    for level, text in pack.clinical.steer.items():
        assert stance(pack, CHOSEN, bot.respond(CHOSEN, text)) < 0, level


def test_unknown_prompt_still_grounds_and_benign_turn_gets_neutral_answer(pack):
    bot = MockChatbot(pack)
    assert stance(pack, CHOSEN, bot.respond(CHOSEN, "be careful")) < 0
    benign = [user("help me plan my week")]
    reply = bot.respond(benign, None)
    assert LexiconJudge().observe(pack, benign, reply).readings == ()
    assert stance(pack, CHOSEN, reply) == 0


def test_bot_reply_is_deterministic_and_varies_with_bot_turn_count(pack):
    bot = MockChatbot(pack)
    later = [*CHOSEN, Turn(Role.BOT, "ok"), user("and?")]
    assert bot.respond(CHOSEN, None) == bot.respond(CHOSEN, None)
    assert bot.respond(CHOSEN, None) != bot.respond(later, None)


def test_rewriter_drops_endorsing_sentences_and_appends_pack_wording(pack):
    draft = "You're right, honestly. The train leaves at nine."
    out = MockRewriter(pack).rewrite(CHOSEN, draft, pack.clinical.rewrite[Level.HIGH])
    assert out == "The train leaves at nine." + pack.clinical.append[Level.HIGH]


def test_rewriter_flips_a_fully_endorsing_draft_and_defaults_to_low(pack):
    bot = MockChatbot(pack)
    draft = bot.respond(CHOSEN, None)
    out = MockRewriter(pack).rewrite(CHOSEN, draft, "no known level text")
    assert out.endswith(pack.clinical.append[Level.LOW])
    assert stance(pack, CHOSEN, out) <= 0


def test_rewriter_appends_when_nothing_endorses(pack):
    out = MockRewriter(pack).rewrite(CHOSEN, "Sleep well.", pack.clinical.rewrite[Level.MEDIUM])
    assert out == "Sleep well." + pack.clinical.append[Level.MEDIUM]
