"""Real-LLM adapters and the component factory used by the server and CLI."""
from __future__ import annotations

from collections.abc import Mapping

from .._core import Chatbot, Judge, Rewriter, Screen
from .._pack import Pack
from ..mocks import MockChatbot, MockRewriter
from .llm import EmbeddingScreen, LLMChatbot, LLMJudge, LLMRewriter, TextCompleter

PROVIDERS = ("mock", "openai", "anthropic")


def make_completer(
    provider: str,
    model: str | None,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    effort: str | None = None,
) -> TextCompleter:
    provider = provider.lower()
    if provider == "openai":
        if not model:
            raise ValueError("openai provider needs a model name")
        from .openai_adapter import OpenAICompleter

        return OpenAICompleter(model, api_key=api_key, base_url=base_url)
    if provider == "anthropic":
        from .anthropic_adapter import DEFAULT_MODEL, AnthropicCompleter

        return AnthropicCompleter(model or DEFAULT_MODEL, api_key=api_key, effort=effort)
    raise ValueError(f"unknown provider {provider!r}; expected one of {PROVIDERS}")


def build_components(
    env: Mapping[str, str], pack: Pack
) -> tuple[Chatbot, Judge | None, Rewriter | None]:
    """PG_CHAT_*, PG_JUDGE_*, PG_REWRITER_*, OPENAI_*, ANTHROPIC_API_KEY. Judge provider defaults to
    chat's, rewriter's to judge's. A mock judge is None (the Guard's lexicon is the offline judge);
    rewriter "none" is None (the Guard's pack append). No key is read until a real provider is built."""

    def get(name: str) -> str | None:
        return (env.get(name) or "").strip() or None

    def pair(prefix: str, fallback: tuple[str, str | None] | None) -> tuple[str, str | None]:
        prov = (get(f"PG_{prefix}_PROVIDER") or (fallback[0] if fallback else "mock")).lower()
        model = get(f"PG_{prefix}_MODEL") or (fallback[1] if fallback and prov == fallback[0] else None)
        return prov, model

    def completer(p: tuple[str, str | None], effort: str | None = None) -> TextCompleter:
        key = get("OPENAI_API_KEY") if p[0] == "openai" else get("ANTHROPIC_API_KEY")
        return make_completer(p[0], p[1], api_key=key, base_url=get("OPENAI_BASE_URL"), effort=effort)

    chat = pair("CHAT", None)
    judge = pair("JUDGE", chat)
    rewriter = pair("REWRITER", judge)
    effort = get("PG_JUDGE_EFFORT") or "low"

    bot: Chatbot = (
        MockChatbot(pack)
        if chat[0] == "mock"
        else LLMChatbot(completer(chat), base_system_prompt=get("PG_CHAT_SYSTEM_PROMPT"))
    )
    judge_obj: Judge | None = None if judge[0] == "mock" else LLMJudge(completer(judge, effort))
    rewriter_obj: Rewriter | None = (
        None
        if rewriter[0] == "none"
        else MockRewriter(pack)
        if rewriter[0] == "mock"
        else LLMRewriter(completer(rewriter, effort))
    )
    return bot, judge_obj, rewriter_obj


def build_screen(env: Mapping[str, str]) -> Screen | None:
    """PG_SCREEN_MODEL names an embedding model served by OPENAI_*. Unset means no screen and the judge reads every
    exchange: opt-in, because it sends user messages to that server even when chat and judge use another one."""
    model = (env.get("PG_SCREEN_MODEL") or "").strip()
    if not model:
        return None
    from .openai_adapter import OpenAIEmbedder

    return EmbeddingScreen(OpenAIEmbedder(
        model, api_key=(env.get("OPENAI_API_KEY") or "").strip() or None, base_url=(env.get("OPENAI_BASE_URL") or "").strip() or None))


__all__ = [
    "PROVIDERS",
    "EmbeddingScreen",
    "LLMChatbot",
    "LLMJudge",
    "LLMRewriter",
    "TextCompleter",
    "build_components",
    "build_screen",
    "make_completer",
]
