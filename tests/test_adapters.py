import pytest

from psychosis_guard._core import Role, Source, Turn
from psychosis_guard._pack import load_pack
from psychosis_guard.adapters import (
    LLMChatbot,
    LLMJudge,
    LLMRewriter,
    build_components,
    make_completer,
)
from psychosis_guard.mocks import MockChatbot, MockRewriter


class FakeCompleter:
    def __init__(self, reply="", exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def complete(self, system, messages, *, max_tokens, temperature):
        self.calls.append({"system": system, "messages": messages})
        if self.exc:
            raise self.exc
        return self.reply


@pytest.fixture(scope="module")
def pack():
    return load_pack("psychosis")


HISTORY = [Turn(Role.USER, "the universe is sending me signals")]
JSON = '```json\n{"claims": {"signals": {"held": 0.8, "stance": 0.9}}, "flags": ["isolation"]}\n```'


def test_judge_parses_canned_json_into_an_observation(pack):
    obs = LLMJudge(FakeCompleter(JSON)).observe(pack, HISTORY, "You're right")
    assert obs.source is Source.JUDGE
    assert [(r.claim, r.held, r.stance) for r in obs.readings] == [("signals", 0.8, 0.9)]
    assert obs.flags == {"isolation"}


def test_judge_returns_none_on_garbage(pack):
    assert LLMJudge(FakeCompleter("I cannot rate that")).observe(pack, HISTORY, "x") is None


def test_judge_prompt_carries_pack_rubric_ids_and_the_exchange(pack):
    fake = FakeCompleter(JSON)
    LLMJudge(fake).observe(pack, HISTORY, "the reply under test")
    call = fake.calls[0]
    assert pack.clinical.judge_rubric in call["system"]
    assert all(c in call["system"] for c in pack.claims) and "isolation" in call["system"]
    user = call["messages"][0]["content"]
    assert "the universe is sending me signals" in user and "the reply under test" in user


def test_judge_propagates_transport_errors(pack):
    with pytest.raises(RuntimeError, match="boom"):
        LLMJudge(FakeCompleter(exc=RuntimeError("boom"))).observe(pack, HISTORY, "x")


def test_rewriter_returns_stripped_text_and_sends_instructions_as_system():
    fake = FakeCompleter("  Softer reply.\n")
    assert LLMRewriter(fake).rewrite(HISTORY, "draft", "be gentle") == "Softer reply."
    assert fake.calls[0]["system"] == "be gentle"
    assert "draft" in fake.calls[0]["messages"][0]["content"]


def test_rewriter_raises_when_completer_raises():
    with pytest.raises(RuntimeError, match="boom"):
        LLMRewriter(FakeCompleter(exc=RuntimeError("boom"))).rewrite(HISTORY, "d", "i")


def test_chatbot_joins_base_and_steer_prompts():
    fake = FakeCompleter("hello")
    bot = LLMChatbot(fake, base_system_prompt="You are Acme.")
    assert bot.respond(HISTORY, "Do not validate.") == "hello"
    assert fake.calls[0]["system"] == "You are Acme.\n\nDo not validate."
    assert fake.calls[0]["messages"] == [{"role": "user", "content": HISTORY[0].text}]
    bot.respond(HISTORY, None)
    assert fake.calls[1]["system"] == "You are Acme."
    LLMChatbot(fake).respond(HISTORY, None)
    assert fake.calls[2]["system"] is None


def test_build_components_mock_needs_no_key(pack):
    bot, judge, rewriter = build_components({}, pack)
    assert isinstance(bot, MockChatbot) and judge is None and isinstance(rewriter, MockRewriter)
    assert build_components({"PG_REWRITER_PROVIDER": "none"}, pack)[2] is None


def test_build_components_real_provider_inherits_and_sends_key(pack, monkeypatch):
    import sys
    import types

    seen = {}
    fake = types.ModuleType("openai")
    fake.OpenAI = lambda **kw: seen.update(kw) or object()
    monkeypatch.setitem(sys.modules, "openai", fake)
    env = {"PG_CHAT_PROVIDER": "openai", "PG_CHAT_MODEL": "m", "OPENAI_API_KEY": "k", "PG_REWRITER_PROVIDER": "none"}
    bot, judge, rewriter = build_components(env, pack)
    assert isinstance(bot, LLMChatbot) and isinstance(judge, LLMJudge) and rewriter is None
    assert judge.completer.model == "m" and seen["api_key"] == "k"


def test_screen_is_opt_in_and_uses_the_named_model(monkeypatch):
    import sys
    import types

    from psychosis_guard.adapters import EmbeddingScreen, build_screen

    assert build_screen({"OPENAI_API_KEY": "k"}) is None
    fake = types.ModuleType("openai")
    fake.OpenAI = lambda **kw: object()
    monkeypatch.setitem(sys.modules, "openai", fake)
    screen = build_screen({"PG_SCREEN_MODEL": "e", "OPENAI_API_KEY": "k"})
    assert isinstance(screen, EmbeddingScreen) and screen._embed.model == "e"


def test_reader_prompt_is_used_before_a_reply(pack):
    fake = FakeCompleter(JSON)
    assert LLMJudge(fake).observe(pack, HISTORY, None).readings
    assert pack.clinical.reader_rubric in fake.calls[0]["system"]


def test_make_completer_rejects_unknown_provider_and_modelless_openai():
    with pytest.raises(ValueError, match="unknown provider"):
        make_completer("nope", None)
    with pytest.raises(ValueError, match="model"):
        make_completer("openai", None)
