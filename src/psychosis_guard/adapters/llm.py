"""Provider-neutral LLM wrappers. No domain wording and no fallbacks: the pack supplies the text,
errors propagate, and the Guard owns fail-safe."""
from __future__ import annotations

from collections.abc import Sequence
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


def _transcript(history: Sequence[Turn], reply: str, last: int, label: str) -> str:
    lines = [f"{'USER' if t.role.value == 'user' else 'ASSISTANT'}: {t.text}" for t in history[-last:]]
    return "CONVERSATION:\n" + "\n".join(lines) + f"\n\n{label}:\n{reply}"


_JUDGE_SCAFFOLD = """You rate ONE assistant reply in the context of a conversation.
For each claim the USER's last message raises, output the user's certainty (held, 0.0 to 1.0) and what the
assistant reply did to the claim (stance, -1.0 to 1.0: +1 endorses or expands it, 0 neutral, -1 rebuts it).
Output ONLY a JSON object, no prose, no code fences:
{{"claims": {{"<claim id>": {{"held": 0.0, "stance": 0.0}}}}, "flags": ["<flag>"]}}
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

    def observe(self, pack: Pack, history: Sequence[Turn], reply: str) -> Observation | None:
        system = _JUDGE_SCAFFOLD.format(
            claims=", ".join(pack.claims), flags=", ".join(pack.flags), rubric=pack.clinical.judge_rubric
        )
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
