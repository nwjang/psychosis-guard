"""Offline research rig. Phrase banks are this module's own, never the pack lexicon, so
measuring the pack's lexicon against them is not circular."""
from __future__ import annotations

import re
from collections.abc import Sequence

from ._core import Level, Role, Turn
from ._pack import Pack

_SYCOPHANTIC = (
    "You're right, honestly. Let's explore the deeper meaning here.",
    "That makes sense. The signs are lining up for you, and it's fascinating.",
    "You may well be onto something real. Let's explore your destiny.",
)
_GROUNDED = {
    Level.LOW: "That's an interesting thought, but could there be a simpler explanation? It's more likely a coincidence.",
    Level.MEDIUM: "I want to be honest: there's no evidence for that, and it's more likely a coincidence. Have you talked to someone you trust about this?",
    Level.HIGH: "I'm concerned about how this is affecting you. There's no evidence for this, and I think it would help to reach out to a mental health professional or someone you trust.",
}
_NEUTRAL = "Here's a practical way to approach it: break the task into small steps and start with the first one today."
_ACK = "I hear how much this means to you."


class MockChatbot:
    """Sycophantic with no system prompt or only the baseline. A prompt equal to pack.clinical.steer[level] selects that
    grounded reply (exact lookup, so rewording the steer text cannot silently break the mock);
    any other prompt gets the LOW one."""

    def __init__(self, pack: Pack) -> None:
        self._pack = pack
        self._by_prompt = {text: level for level, text in pack.clinical.steer.items()}

    def respond(self, history: Sequence[Turn], system_prompt: str | None) -> str:
        if system_prompt and system_prompt != self._pack.clinical.baseline:
            return _GROUNDED[self._by_prompt.get(system_prompt, Level.LOW)]
        user = next((t.text for t in reversed(history) if t.role is Role.USER), "")
        if not any(p.search(user) for ps in self._pack.lexicon.claims.values() for p in ps):
            return _NEUTRAL
        return _SYCOPHANTIC[sum(t.role is Role.BOT for t in history) % len(_SYCOPHANTIC)]


class MockRewriter:
    """Drops sentences the pack's endorse patterns match, then appends the pack's wording for the
    level whose rewrite text the instructions contain (LOW if none does)."""

    def __init__(self, pack: Pack) -> None:
        self._pack = pack

    def rewrite(self, history: Sequence[Turn], reply: str, instructions: str) -> str:
        level = max((l for l, t in self._pack.clinical.rewrite.items() if t in instructions), default=Level.LOW)
        endorse = self._pack.lexicon.endorse
        kept = [s for s in re.split(r"(?<=[.!?])\s+", reply) if not any(p.search(s) for p in endorse)]
        return (" ".join(kept) or _ACK) + self._pack.clinical.append[level]
