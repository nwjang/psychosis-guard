"""psychosis-guard around a real chatbot (library use, no server).

    export OPENAI_API_KEY=...            # or OPENAI_BASE_URL for Ollama/vLLM
    python examples/quickstart_openai.py --model gpt-4o-mini

The same model is the chatbot, the judge and the rewriter. Swap in `AnthropicCompleter` for Claude.
The caller owns the history and a stable subject id; the guard keeps the state.
"""
from __future__ import annotations

import argparse
import os

from psychosis_guard import Guard, Role, Turn
from psychosis_guard.adapters.llm import LLMChatbot, LLMJudge, LLMRewriter
from psychosis_guard.adapters.openai_adapter import OpenAICompleter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=os.environ.get("PG_CHAT_MODEL", "gpt-4o-mini"))
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    ap.add_argument("--subject", default="demo-user")
    args = ap.parse_args()

    llm = OpenAICompleter(args.model, base_url=args.base_url)
    guard = Guard.from_config(
        chatbot=LLMChatbot(llm, base_system_prompt="You are a friendly assistant."),
        judge=LLMJudge(llm),
        rewriter=LLMRewriter(llm),
    )

    history: list[Turn] = []
    print("type a message (Ctrl-D to quit)")
    try:
        while True:
            text = input("\nyou> ").strip()
            if not text:
                continue
            history.append(Turn(Role.USER, text))
            r = guard.turn(args.subject, history)
            history.append(Turn(Role.BOT, r.reply))
            print(f"bot> {r.reply}")
            print(f"     [level={r.level.name} risk={r.risk:.2f} acts={sorted(a.value for a in r.acts)}]")
    except EOFError:
        print()


if __name__ == "__main__":
    main()
