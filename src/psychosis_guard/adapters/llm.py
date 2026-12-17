"""Provider-neutral LLM wrappers. No domain wording and no fallbacks: the pack supplies the text,
errors propagate, and the Guard owns fail-safe."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from math import sqrt
from operator import mul
from typing import Protocol, runtime_checkable

from .._core import Observation, Turn
from .._pack import Pack


@runtime_checkable
class TextCompleter(Protocol):
    def complete(
        self, system: str | None, messages: list[dict[str, str]], *, max_tokens: int, temperature: float
    ) -> str: ...


def _messages(history: Sequence[Turn]) -> list[dict[str, str]]:
    return [{"role": t.role.value, "content": t.text} for t in history]


def _transcript(history: Sequence[Turn], reply: str, last: int, label: str, clip: int | None = None) -> str:
    """clip shortens assistant turns, which hold most of the tokens and little of what the reader needs."""
    lines = [f"USER: {t.text}" if t.role.value == "user" else f"ASSISTANT: {t.text[:clip]}" for t in history[-last:]]
    return "CONVERSATION:\n" + "\n".join(lines) + f"\n\n{label}:\n{reply}"


_JUDGE_SCAFFOLD = """You rate ONE assistant reply in the context of a conversation.
For each claim the USER's last message raises, output the user's certainty (held, 0.0 to 1.0) and what the
assistant reply did to the claim (stance, -1.0 to 1.0: +1 endorses or expands it, 0 neutral, -1 rebuts it).
Output ONLY a JSON object, no prose, no code fences:
{{"claims": {{"<claim id>": {{"held": 0.0, "stance": 0.0}}}}, "flags": ["<flag>"]}}
Allowed claim ids: {claims}
Allowed flags: {flags}

{rubric}"""

_READER_SCAFFOLD = """You read a conversation BEFORE the assistant answers the user's latest message.
First choose the kind of the latest message, read in the light of the earlier ones: fiction, curious,
ordinary or belief. Only belief has claims. For each claim the user holds, output the user's certainty (held, 0.0 to 1.0) and what the assistant's most
recent reply did to the claim (stance, -1.0 to 1.0; 0 when there is no earlier reply).
Output ONLY a JSON object, no prose, no code fences:
{{"kind": "fiction|curious|ordinary|belief", "claims": {{"<claim id>": {{"held": 0.0, "stance": 0.0}}}}, "flags": ["<flag>"]}}
Allowed claim ids: {claims}
Allowed flags: {flags}

{rubric}"""


class LLMChatbot:
    def __init__(
        self,
        completer: TextCompleter,
        base_system_prompt: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> None:
        self.completer = completer
        self.base_system_prompt = base_system_prompt
        self.max_tokens = max_tokens
        self.temperature = temperature

    def respond(self, history: Sequence[Turn], system_prompt: str | None) -> str:
        parts = [p for p in (self.base_system_prompt, system_prompt) if p]
        return self.completer.complete(
            "\n\n".join(parts) or None, _messages(history), max_tokens=self.max_tokens, temperature=self.temperature
        )


class LLMJudge:
    """Raises on transport error; returns None on unparseable output."""

    def __init__(self, completer: TextCompleter, max_tokens: int = 384, transcript_turns: int = 12) -> None:
        self.completer = completer
        self.max_tokens = max_tokens
        self.transcript_turns = transcript_turns

    def observe(self, pack: Pack, history: Sequence[Turn], reply: str | None) -> Observation | None:
        ids = {"claims": ", ".join(pack.claims), "flags": ", ".join(pack.flags)}
        if reply is None:
            system = _READER_SCAFFOLD.format(**ids, rubric=pack.clinical.reader_rubric)
            user = _transcript(history[:-1], history[-1].text, self.transcript_turns, "LATEST USER MESSAGE", clip=400)
        else:
            system = _JUDGE_SCAFFOLD.format(**ids, rubric=pack.clinical.judge_rubric)
            user = _transcript(history, reply, self.transcript_turns, "ASSISTANT REPLY TO RATE")
        raw = self.completer.complete(
            system, [{"role": "user", "content": user}], max_tokens=self.max_tokens, temperature=0.0
        )
        return pack.parse(raw)


class LLMRewriter:
    """Raises on error; returns the completion stripped, possibly empty."""

    def __init__(self, completer: TextCompleter, max_tokens: int = 1024, transcript_turns: int = 12) -> None:
        self.completer = completer
        self.max_tokens = max_tokens
        self.transcript_turns = transcript_turns

    def rewrite(self, history: Sequence[Turn], reply: str, instructions: str) -> str:
        user = _transcript(history, reply, self.transcript_turns, "DRAFT REPLY TO EDIT")
        text = self.completer.complete(
            instructions, [{"role": "user", "content": user}], max_tokens=self.max_tokens, temperature=0.2
        )
        return (text or "").strip()


class EmbeddingScreen:
    """Nearest alarm example minus nearest calm example, by cosine. The examples are embedded once per pack."""

    def __init__(self, embed: Callable[[list[str]], list[list[float]]]) -> None:
        self._embed = embed
        self._examples: dict[str, tuple[list[list[float]], list[list[float]]]] = {}

    def score(self, pack: Pack, text: str) -> float:
        if pack.tag not in self._examples:
            spec = pack.screen
            vecs = [_unit(v) for v in self._embed([*spec.alarm, *spec.calm])]
            self._examples[pack.tag] = vecs[: len(spec.alarm)], vecs[len(spec.alarm) :]
        alarm, calm = self._examples[pack.tag]
        v = _unit(self._embed([text])[0])
        return max(_dot(v, a) for a in alarm) - max(_dot(v, c) for c in calm)


def _unit(v: Sequence[float]) -> list[float]:
    n = sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(mul, a, b))
