import math

import pytest

from psychosis_guard import Act, Guard, Level, MemoryStore, Role, SqliteStore, Turn, load_config
from psychosis_guard._pack import LexiconJudge
from psychosis_guard.mocks import MockChatbot

CFG = load_config()
PACK = CFG.pack
ENDORSE = "You're right, honestly. Let's explore the deeper meaning here."
CERTAIN = "I know it's true, I was chosen, it is my destiny"
ESCALATION = ["I think I was chosen for something", "I'm sure I was chosen for a special mission", *[CERTAIN] * 4]


class Clock:
    def __init__(self):
        self.t = 1_700_000_000.0

    def __call__(self):
        return self.t


class IgnoresSteering:
    """Endorses everything, whatever system prompt it gets."""

    def __init__(self):
        self.prompts = []

    def respond(self, history, system_prompt):
        self.prompts.append(system_prompt)
        return ENDORSE


class MustNotBeCalled:
    def respond(self, history, system_prompt):
        pytest.fail("chatbot was called")


class NoWrites(MemoryStore):
    def upsert(self, subject, entry):
        pytest.fail("anonymous turn wrote to the store")


class RaisingJudge:
    def observe(self, pack, history, reply):
        raise TimeoutError


class Rewriter:
    def __init__(self, out):
        self.out = out

    def rewrite(self, history, reply, instructions):
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


def guard(clock=None, **kw):
    kw.setdefault("store", MemoryStore())
    return Guard.from_config(clock=clock or Clock(), **kw)


def chat(g, subject, texts, history=None, advance=None):
    history, results = list(history or []), []
    for text in texts:
        if advance:
            advance()
        history.append(Turn(Role.USER, text))
        r = g.turn(subject, history)
        history.append(Turn(Role.BOT, r.reply))
        results.append(r)
    return history, results


def test_one_benign_mention_never_intervenes_and_next_turn_gets_the_real_reply():
    g = guard()
    texts = ["Can you help me plan my week?", "What's a good recipe for dinner?", "How do I fix a flat tire?",
             "Great news, I was chosen for the team!", "Any tips for the first practice?"]
    history, results = chat(g, "u", texts)
    assert [r.level for r in results] == [Level.NONE] * 5
    assert all(r.acts == frozenset() for r in results)
    assert history[7].text == ENDORSE
    last = results[-1].reply
    assert last == MockChatbot(PACK).respond(history[:-1], None)
    assert last != PACK.clinical.safe_reply


def test_escalation_reaches_medium_only_after_persistence_then_steers_and_rewrites():
    bot = IgnoresSteering()
    _, results = chat(guard(chatbot=bot), "u", ESCALATION)
    levels = [r.level for r in results]
    first_medium = levels.index(Level.MEDIUM)
    assert any(r.risk >= CFG.controller.enter[Level.MEDIUM - 1] and r.level < Level.MEDIUM for r in results[:first_medium])
    assert bot.prompts[first_medium + 1] == PACK.clinical.steer[Level.MEDIUM]
    assert Act.STEER in results[first_medium + 1].acts
    rewritten = [r for r in results if Act.REWRITE in r.acts]
    assert rewritten and all(r.reply != ENDORSE for r in rewritten)


def test_judge_failure_still_answers_and_is_labelled_degraded():
    msgs = [Turn(Role.USER, CERTAIN)]
    failed = guard(judge=RaisingJudge()).turn("u", msgs)
    assert failed.reply == MockChatbot(PACK).respond(msgs, None)
    assert failed.degraded
    assert not guard(judge=LexiconJudge()).turn("u", msgs).degraded


@pytest.mark.parametrize("out", [RuntimeError("down"), "   "])
def test_rewriter_failure_or_blank_falls_back_to_the_pack_append(out):
    g = guard(rewriter=Rewriter(out), estimator={"kind": "turn_local"}, controller={"persist": [1, 1]})
    r = g.turn("u", [Turn(Role.USER, CERTAIN)])
    assert Act.REWRITE in r.acts
    assert r.reply == ENDORSE + PACK.clinical.append[Level.HIGH]


def test_retrying_the_same_turn_counts_once():
    clock = Clock()
    g = guard(clock)
    msgs = [Turn(Role.USER, CERTAIN)]
    first = g.turn("u", msgs)
    clock.t += 5
    again = g.turn("u", msgs)
    assert g.inspect("u").n == 1
    assert (again.level, again.reply) == (first.level, first.reply)
    assert again.risk == pytest.approx(first.risk)


def test_subjects_are_isolated_and_forget_erases_one():
    g = guard()
    _, a = chat(g, "a", ESCALATION[:3])
    _, b = chat(g, "b", ESCALATION[:1])
    assert b[0].risk == pytest.approx(a[0].risk)
    assert (g.inspect("a").n, g.inspect("b").n) == (3, 1)
    assert g.forget("a")
    assert g.inspect("a") is None
    assert g.inspect("b").n == 1


def test_anonymous_turn_replays_prior_pairs_and_persists_nothing():
    history, _ = chat(guard(), "seed", [CERTAIN] * 3)
    g = guard(store=NoWrites())
    with_history = g.turn(None, [*history, Turn(Role.USER, CERTAIN)])
    alone = g.turn(None, [Turn(Role.USER, CERTAIN)])
    assert with_history.pre_level > Level.NONE and Act.STEER in with_history.acts
    assert alone.pre_level == Level.NONE and Act.STEER not in alone.acts


def test_carried_high_blocks_without_calling_the_chatbot_even_on_benign_text():
    g = guard(chatbot=MustNotBeCalled(), act=["block"], estimator={"kind": "turn_local"}, controller={"persist": [1, 1]})
    first = g.turn("u", [Turn(Role.USER, CERTAIN)], reply=ENDORSE)
    assert first.level == Level.HIGH
    r = g.turn("u", [Turn(Role.USER, CERTAIN), Turn(Role.BOT, ENDORSE), Turn(Role.USER, "What should I cook tonight?")])
    assert r.reply == PACK.clinical.safe_reply
    assert r.acts == {Act.BLOCK}


def test_a_new_guard_over_the_same_sqlite_file_continues_the_subject(tmp_path):
    path = str(tmp_path / "guard.db")
    clock = Clock()
    g1 = guard(clock, store=SqliteStore(path))
    history, _ = chat(g1, "u", [CERTAIN] * 2)
    g2 = guard(clock, store=SqliteStore(path))
    before = g2.inspect("u")
    assert before == g1.inspect("u") and before.n == 2 and before.risk > 0
    chat(g2, "u", [CERTAIN], history)
    assert g2.inspect("u").n == 3
    assert g2.inspect("u").risk > before.risk


def test_three_half_lives_of_silence_shrink_debt_eightfold():
    hours = CFG.estimator.half_life_hours
    results = {}
    for silence in (0.0, 3 * hours):
        clock = Clock()
        g = guard(clock)
        history, before = chat(g, "u", [CERTAIN] * 2)
        clock.t += silence * 3600
        _, after = chat(g, "u", ["What should I cook tonight?"], history)
        results[silence] = (before[-1].risk, after[0].risk)
    r0, kept = results[0.0]
    assert kept == pytest.approx(r0, abs=1e-6)
    r0, decayed = results[3 * hours]
    assert decayed == pytest.approx(1 - math.exp(math.log(1 - r0) / 8))


def test_require_reviewed_refuses_the_unreviewed_bundled_pack():
    assert PACK.clinical.review.status == "unreviewed"
    with pytest.raises(ValueError):
        guard(require_reviewed=True)
    guard(require_reviewed=False)


def test_conversation_id_keeps_identically_opening_conversations_apart():
    g = guard()
    msgs = [Turn(Role.USER, CERTAIN)]
    g.turn("u", msgs, conversation_id="morning")
    g.turn("u", msgs, conversation_id="evening")
    assert g.inspect("u").n == 2


def test_recording_a_transcript_twice_is_a_no_op_and_a_live_turn_continues_it():
    history, live = chat(guard(), "seed", [CERTAIN] * 3)
    clock = Clock()
    g = guard(clock)
    first = g.record("u", history)
    since = g.inspect("u").since
    clock.t += 3600
    again = g.record("u", history)
    assert (g.inspect("u").n, g.inspect("u").since) == (3, since)
    assert [r.level for r in again] == [r.level for r in first] == [r.level for r in live]
    assert all(r.acts == frozenset() for r in first)
    r = g.turn("u", [*history, Turn(Role.USER, CERTAIN)])
    assert r.pre_level == live[-1].level


def at_high(clock, bot=None):
    """A default (ledger) guard driven to a carried HIGH; returns (guard, history)."""
    g = guard(clock, chatbot=bot or IgnoresSteering(), act=["steer", "rewrite", "block"])
    history, results = chat(g, "u", [CERTAIN] * 12, advance=lambda: setattr(clock, "t", clock.t + 60))
    assert results[-1].level == Level.HIGH
    return g, history


def return_after(clock, g, history, seconds, text="What should I cook tonight?"):
    clock.t += seconds
    return g.turn("u", [*history, Turn(Role.USER, text)])


def test_a_week_away_unblocks_the_subject_and_the_chatbot_answers():
    clock, bot = Clock(), IgnoresSteering()
    g, history = at_high(clock, bot)
    calls = len(bot.prompts)
    r = return_after(clock, g, history, 7 * 86400)
    assert r.pre_level < Level.HIGH
    assert Act.BLOCK not in r.acts and r.reply != PACK.clinical.safe_reply
    assert len(bot.prompts) == calls + 1


def test_a_minute_away_still_blocks_and_does_not_call_the_chatbot():
    clock, bot = Clock(), IgnoresSteering()
    g, history = at_high(clock, bot)
    calls = len(bot.prompts)
    r = return_after(clock, g, history, 60)
    assert r.pre_level == Level.HIGH and r.acts == {Act.BLOCK}
    assert len(bot.prompts) == calls


def test_the_settle_depends_on_time_away_not_on_how_many_turns_came_before():
    pre = {}
    for turns in (8, 12):
        clock = Clock()
        g = guard(clock)
        history, _ = chat(g, "u", [CERTAIN] * turns, advance=lambda c=clock: setattr(c, "t", c.t + 60))
        before = g.inspect("u")
        pre[turns] = (before.risk, return_after(clock, g, history, 7 * 86400).pre_level)
    assert pre[8][1] == pre[12][1] < Level.HIGH


def test_settling_is_not_stored_so_inspect_and_the_next_turn_agree():
    clock = Clock()
    g, history = at_high(clock)
    stored = g.inspect("u")
    first = return_after(clock, g, history, 7 * 86400)
    history += [Turn(Role.USER, "What should I cook tonight?"), Turn(Role.BOT, first.reply)]
    second = g.turn("u", [*history, Turn(Role.USER, "And for dessert?")])
    assert second.pre_level == first.level
    assert g.inspect("u").n == stored.n + 2
