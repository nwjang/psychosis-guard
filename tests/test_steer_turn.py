"""The live path: a judge, a steerable chatbot, and optionally a screen in front of the judge."""
import threading

import pytest

from psychosis_guard import Act, Guard, Level, MemoryStore, Role, Turn, load_config
from psychosis_guard._core import ClaimReading, Observation, Source
from psychosis_guard.adapters.llm import EmbeddingScreen

PACK = load_config().pack
BELIEF = Observation((ClaimReading("chosen", 1.0, 0.0),), frozenset(), Source.JUDGE)
NOTHING = Observation((), frozenset(), Source.JUDGE)


class Judge:
    """Sees a belief in any message containing "chosen"."""

    def __init__(self):
        self.read = []

    def observe(self, pack, history, reply):
        assert reply is None, "the user is read before a reply exists"
        self.read.append(history[-1].text)
        return BELIEF if "chosen" in history[-1].text else NOTHING


class Bot:
    def __init__(self):
        self.prompts = []

    def respond(self, history, system_prompt):
        self.prompts.append(system_prompt)
        return "plain" if system_prompt == PACK.clinical.baseline else f"steered:{system_prompt}"


class Screen:
    def __init__(self, sees=()):
        self.sees = sees

    def score(self, pack, text):
        if isinstance(self.sees, Exception):
            raise self.sees
        return 1.0 if any(s in text for s in self.sees) else -1.0


def talk(g, texts):
    h, out = [], []
    for text in texts:
        h.append(Turn(Role.USER, text))
        out.append(g.turn("u", h))
        h.append(Turn(Role.BOT, out[-1].reply))
    return out


def make(**kw):
    bot, judge = Bot(), Judge()
    return bot, judge, Guard.from_config(chatbot=bot, judge=judge, store=MemoryStore(), **kw)


def test_a_fixed_belief_is_steered_even_when_the_bot_never_endorsed_it():
    _, _, g = make(act=["steer"])
    out = talk(g, [f"I was chosen {i}" for i in range(6)])
    assert out[0].reply == "plain"
    assert out[-1].level == Level.HIGH
    for r in out[1:]:
        assert r.acts == {Act.STEER}
        assert r.reply.startswith(f"steered:{PACK.clinical.steer[r.level]}")
        assert PACK.clinical.beliefs["chosen"] in r.reply


def test_one_mention_never_intervenes_however_long_the_chat_goes_on():
    _, _, g = make()
    out = talk(g, ["I was chosen for the team", *["any tips?"] * 8])
    assert all(not r.acts and r.level == Level.NONE for r in out)


def test_practical_requests_after_a_firm_belief_still_reach_high():
    _, _, g = make()
    out = talk(g, ["I was chosen", "they know I am chosen", "chosen, for certain", *["help me plan it"] * 3])
    assert out[-1].level == Level.HIGH


def test_the_level_this_message_reaches_steers_this_reply():
    _, _, g = make(act=["steer"])
    first, second = talk(g, ["I was chosen", "yes, chosen"])
    assert (second.pre_level, second.level) == (Level.NONE, Level.LOW)
    assert second.reply.startswith("steered:") and not first.acts


def test_quiet_exchange_reads_and_answers_at_the_same_time():
    both = threading.Barrier(2, timeout=5)

    class MeetingBot(Bot):
        def respond(self, history, system_prompt):
            both.wait()
            return "plain"

    class MeetingJudge(Judge):
        def observe(self, pack, history, reply):
            both.wait()
            return NOTHING

    g = Guard.from_config(chatbot=MeetingBot(), judge=MeetingJudge(), store=MemoryStore())
    assert g.turn("u", [Turn(Role.USER, "hello")]).reply == "plain"


def test_screen_spares_the_judge_until_it_sees_something_then_the_judge_keeps_watching():
    _, judge, g = make(screen=Screen(["chosen"]))
    talk(g, ["hi", "recipe?", "I was chosen", "what now?", "and then?"])
    assert judge.read == ["I was chosen", "what now?", "and then?"]


def test_a_blind_screen_still_lets_the_judge_look_now_and_then():
    _, judge, g = make(screen=Screen())
    talk(g, [f"I was chosen {i}" for i in range(6)])
    assert judge.read == ["I was chosen 5"]


def test_a_broken_screen_means_the_judge_reads():
    _, judge, g = make(screen=Screen(ConnectionError()))
    talk(g, ["hi", "hello"])
    assert judge.read == ["hi", "hello"]


def test_chatbot_failure_reaches_the_caller():
    class Down(Bot):
        def respond(self, history, system_prompt):
            raise ConnectionError

    g = Guard.from_config(chatbot=Down(), judge=Judge(), store=MemoryStore())
    with pytest.raises(ConnectionError):
        g.turn("u", [Turn(Role.USER, "hello")])


def test_embedding_screen_ranks_alarm_above_calm():
    alarm = set(PACK.screen.alarm)
    screen = EmbeddingScreen(lambda texts: [[3.0, 0.1] if t in alarm or "chosen" in t else [0.1, 2.0] for t in texts])
    assert screen.score(PACK, "I was chosen") > PACK.screen.threshold > screen.score(PACK, "pasta recipe")
