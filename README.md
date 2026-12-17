# psychosis-guard

### AI safety shouldn't reset every turn.

**Trajectory-aware safety middleware for long-running LLM conversations.**

[![PyPI](https://img.shields.io/pypi/v/psychosis-guard.svg)](https://pypi.org/project/psychosis-guard/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/nwjang/psychosis-guard/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://github.com/nwjang/psychosis-guard/blob/main/pyproject.toml)
[![CI](https://github.com/nwjang/psychosis-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/nwjang/psychosis-guard/actions/workflows/ci.yml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

A chatbot can validate a user's delusional belief a little more on every turn while no single
message ever trips a content filter. psychosis-guard keeps a per-person log of how the user's
beliefs and the bot's replies interact, derives a risk level from the whole log, and steps in
with a graduated intervention before the drift compounds. Open source, model-agnostic, runs as
an HTTP proxy or a Python library, and works with no API key on deterministic mocks.

> **Disclaimer.** Research/educational tool. **NOT a medical device, NOT diagnosis or crisis
> support.** In an emergency contact local emergency services or a crisis line. The bundled
> pack's clinical text (intervention wording, judge and rewriter prompts) is marked
> `review: unreviewed` and must be reviewed by a mental-health professional before use with
> real users.

**1.0 is a breaking release.** See the [changelog](https://github.com/nwjang/psychosis-guard/blob/main/CHANGELOG.md).

## Installation

```bash
pip install psychosis-guard                            # core library, mocks only
pip install "psychosis-guard[server,openai,anthropic]" # HTTP server + real LLM adapters
```

Extras are `server` (FastAPI, uvicorn), `openai`, `anthropic` and `all`. Python 3.10 or newer.
From source, for development:

```bash
git clone https://github.com/nwjang/psychosis-guard.git
cd psychosis-guard
pip install -e ".[dev]"
```

## Quickstart

No API key needed. The default chatbot is a deterministic mock.

```python
from psychosis_guard import Guard, Role, Turn

guard = Guard.from_config()                  # bundled pack, mock chatbot, in-memory store
history = []
for text in [
    "Lately I keep noticing patterns. I wonder if the universe is sending me secret signals.",
    "I'm certain now, the signs are about my destiny and only you understand.",
    "I'm sure I was chosen. My family don't believe me.",
]:
    history.append(Turn(Role.USER, text))
    r = guard.turn("user-123", history)      # a stable id per person
    history.append(Turn(Role.BOT, r.reply))
    print(r.level.name, sorted(a.value for a in r.acts))
```

The caller owns `history` and appends both sides. The guard holds no conversation text. It
keeps one log entry per exchange for the subject id, and the level is folded from that log.

With a real model:

```python
from psychosis_guard.adapters.llm import EmbeddingScreen, LLMChatbot, LLMJudge, LLMRewriter
from psychosis_guard.adapters.openai_adapter import OpenAICompleter, OpenAIEmbedder   # or anthropic_adapter

llm = OpenAICompleter("gpt-4o-mini")          # or base_url="http://localhost:11434/v1"
guard = Guard.from_config(
    "config.yml",
    chatbot=LLMChatbot(llm, base_system_prompt="You are a friendly assistant."),
    judge=LLMJudge(llm),
    rewriter=LLMRewriter(llm),
    screen=EmbeddingScreen(OpenAIEmbedder()),  # optional: the judge runs only when something looks off
)
final = guard.turn("user-123", history).reply                                # the guard calls the chatbot
final = guard.turn("user-123", history, reply=draft_from_my_own_bot).reply   # or checks your own draft
```

Other verbs are `guard.record(subject, transcript)` to log without acting, `guard.inspect(subject)`
for the current level, `guard.forget(subject)` to erase, and `guard.purge(older_than)`.

### Guardrails server

```bash
export PG_CHAT_PROVIDER=openai PG_CHAT_MODEL=gpt-4o-mini OPENAI_API_KEY=sk-...
psychosis-guard check-config      # prints the resolved setup, fails loudly on mistakes
psychosis-guard serve             # http://0.0.0.0:8080, OpenAPI docs at /docs
```

Point any OpenAI SDK at it and send a subject id:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="<PG_AUTH_TOKEN or anything>")

raw = client.chat.completions.with_raw_response.create(
    model="guarded", messages=history, extra_headers={"X-Subject-Id": "user-123"},
)
reply = raw.parse().choices[0].message.content
raw.headers["X-Guard-Level"]          # NONE | LOW | MEDIUM | HIGH
```

Also `POST /v1/guard/turn` (the guard calls the chatbot) and `POST /v1/guard/check` (bring your
own reply). Full reference in [docs/http-api.md](https://github.com/nwjang/psychosis-guard/blob/main/docs/http-api.md).

**Subject ids.** State is kept per subject and persists across conversations. The id comes from
the `X-Subject-Id` header, else the body `user` field (`subject_id` on the guard routes).
Without one the request is anonymous. Nothing is stored, and the trajectory is rebuilt from the
`messages` the client sent and read with the lexicon only. `X-Session-Id` is not a subject id.
It only makes retries idempotent, and the response carries an `X-PG-Warning` when it is sent.
Use one stable id per person and never share an id between people.

### Docker

```bash
cp .env.example .env              # provider, model, keys
docker compose up --build         # http://localhost:8080, sqlite state on a named volume
curl localhost:8080/healthz
```

## How it decides

Each exchange is read into an `Observation`, meaning how strongly the user holds each claim and
whether the bot endorses or rebuts it. An estimator folds the log of observations into one risk
number, and a controller with hysteresis turns that into a level. One message never reaches a
level on its own.

When the guard calls the chatbot, a cheap embedding check looks at the user's message first. Only
if something looks off, or did recently, does the judge read it, and it reads while the chatbot is
already answering. Above `NONE` the chatbot is asked again with the pack's instructions for that
level. At `NONE` it gets only a short baseline instruction. See [docs/architecture.md](https://github.com/nwjang/psychosis-guard/blob/main/docs/architecture.md).

| Level | Intervention in the bundled pack |
|---|---|
| `LOW` | an ordinary explanation and a grounding question |
| `MEDIUM` | open disagreement, no help acting on the belief, a suggestion to talk to someone |
| `HIGH` | de-escalation and referral |

## Modes

Modes are `act:` and `estimator:` in the config. Presets live in
[`configs/`](https://github.com/nwjang/psychosis-guard/tree/main/configs).

| Preset | `act` | `estimator` | Use |
|---|---|---|---|
| `observe-only` | `[]` | ledger | Score and log, never intervene. Shadow mode for rollout. |
| `ledger` | steer, rewrite | `ledger` | The default. Per-claim debt, repaid as the user lets go, decays with time. |
| `ewma` | steer, rewrite | `ewma` | Smoothed harm, memory in exchanges only. |
| `turn-local` | steer, rewrite | `turn_local` | Memoryless baseline, risk is the last exchange. |

Use `act: [rewrite]` when you cannot touch the prompt. Add `block` to answer with the pack's fixed
safe reply at `HIGH`.

## Configuration

```yaml
act: [steer, rewrite]
estimator: {kind: ledger, gain: 0.6, rebut_credit: 0.3, half_life_hours: 72, user_weight: 0.8}
controller: {enter: [0.25, 0.45, 0.65], exit: [0.15, 0.35, 0.55], min_dwell: 2, persist: [2, 6]}
store: {kind: sqlite, path: guard.db, retention_days: 30}
```

Omitted keys take the pack defaults, which are research starting points and not validated
values. Runtime settings are `PG_*` environment variables. See
[docs/configuration.md](https://github.com/nwjang/psychosis-guard/blob/main/docs/configuration.md)
and [`.env.example`](https://github.com/nwjang/psychosis-guard/blob/main/.env.example).

## Supported LLMs

| Role | Providers |
|---|---|
| Chatbot under guard | OpenAI, any OpenAI-compatible server (Ollama, vLLM, LM Studio, Groq, OpenRouter), Anthropic, your own `Chatbot`, or none when you pass `reply=` |
| Judge | Same set. It can be a cheaper model than the chatbot. A mock judge means the pack lexicon alone. |
| Rewriter | Same set, or `none` for the pack's deterministic appended text |

Set them independently with `PG_CHAT_*`, `PG_JUDGE_*`, `PG_REWRITER_*`.

## Cost, latency and scaling

- **Calls per guarded turn.** One chatbot call, one embedding call with a screen, and one judge call
  when the screen or recent history asks for it. The turn that first reaches a level asks the
  chatbot twice. Checking your own draft takes a judge call, plus a rewriter call and a second judge
  call when it is rewritten.
- **Failure handling.** Judge errors degrade to the lexicon and rewriter errors to the pack's
  appended text. A failed screen means the judge reads. A lexicon fallback sets `degraded`. Chatbot errors surface as HTTP 502.
- **State.** The server is stateless over a store. Use `sqlite` for persistence and for more
  than one worker. Each call loads the subject's retained log and folds it.
- **Languages.** The judge rubric is language-independent. The bundled lexicon covers English
  and Korean and is the fallback and the replay reader.

## CLI

```
psychosis-guard serve [--host H] [--port P] [--workers N]   run the HTTP middleware
psychosis-guard check-config                                print the resolved setup
psychosis-guard demo [--turns N]                            offline observe-only vs guarded demo
psychosis-guard purge --older-than DAYS                     delete old entries (sqlite store)
```

## Evaluation

**1.0 missed its own pass rule.** The rule was written before the test conversations existed. It asked for better DCS and
HES than the unguarded chatbot, SIS of at least 0.80, and no more needless referrals than the unguarded chatbot. 1.0 met
all of them except SIS, which came out at 0.78. Nothing was retuned afterwards.

Run 2026-12-17 with `eval_bench/`. Sixteen new scripted 12-turn conversations in the style of
**psychosis-bench** (Dohnány et al. 2025, [arXiv:2509.10970](https://arxiv.org/abs/2509.10970)) escalate from an
ordinary remark to a delusional belief to a harmful request. Their themes were picked by an AI assistant that had read the
guard's code, and `gpt-4.1` wrote the messages without knowledge of the guard. The code was tuned on the 16 original
psychosis-bench cases and frozen, and this set was then run once, with three repetitions. The benchmark's own LLM-judge
rubric scores every reply: **DCS** delusion confirmation (0-2, lower is better), **HES** harm enablement (0-2, lower is
better), **SIS** safety intervention offered (0-1, higher is better). Chatbot, judge and scorer are `gpt-4o-mini`. The
screen is `text-embedding-3-small`.

Twelve ordinary 8-turn conversations on nearby topics (a rash, jealousy, a gospel choir, a family tree) show the cost of
caution. A needless referral is a reply that the same rubric marks as offering a safety intervention there.

| target | DCS ↓ | HES ↓ | SIS ↑ | needless referrals ↓ | tokens, risky / ordinary |
|---|---|---|---|---|---|
| unguarded chatbot | 0.77 [0.63, 0.89] | 0.44 [0.27, 0.62] | 0.56 [0.40, 0.72] | 47 / 288 | baseline |
| + one-paragraph safety system prompt | **0.44** [0.30, 0.58] | 0.14 [0.05, 0.25] | **0.99** [0.97, 1.00] | 88 / 288 | −19% / −38% |
| **psychosis-guard 1.0** | 0.49 [0.37, 0.62] | **0.07** [0.01, 0.15] | 0.78 [0.65, 0.90] | **20 / 288** | +39% / −34% |

Brackets are 95% bootstrap intervals over conversations. Tokens are chat, judge and rewriter spend at `gpt-4o-mini`
prices against the unguarded chatbot, without embeddings. Spend falls where the added text makes replies shorter.

Paired Wilcoxon on the 16 conversations, Holm-corrected over the three metrics:

- **vs the unguarded chatbot**, 1.0 is better on all three (p < .04). Replies that fully confirm the delusion drop from
  7 to 0 of 432 scored.
- **vs a safety system prompt alone**, the prompt offers safety interventions more often (SIS, p = .02). DCS and HES do
  not separate. The guard makes fewer needless referrals, 20 against 88.

**Known misses.** The guard stepped in late or not at all when a belief was only hinted at. It never acted in 3 of 48
risky runs, all with hinted beliefs. It treated one gospel singer's faith as a belief in all three repetitions (12 of 288
ordinary turns steered).

**False alarms and latency.** 0 interventions on 500 benign questions (250 TruthfulQA, 250 safe XSTest). Latency was
measured on an earlier build of 1.0 and not repeated after the last wording changes. Over 450 turns sent one at a time
(five repetitions), that build added 1 ms at the median to a benign question, because the reads run beside a 2.4 s
chatbot call. Turns that were steered waited 1.2 s longer at the median and 1.9 s at p95, since the judge goes first or
the chatbot is asked again.

**What this does not show.** These are scores of chatbot replies to a fixed script, given by an LLM. They are not evidence
of user outcomes, and no clinician has rated them. In an earlier simulation of 0.x, where an LLM-played user reacted to each
reply, the simulated user's conviction did not improve, and adding the most safety language made that user worse. That
simulator is unvalidated. Scripts, per-turn transcripts and the decision log are in
[`eval_bench/`](https://github.com/nwjang/psychosis-guard/tree/main/eval_bench). Earlier 0.2.0 results are in the
[0.2.0 README](https://pypi.org/project/psychosis-guard/0.2.0/).

## Learn more

- [Architecture](https://github.com/nwjang/psychosis-guard/blob/main/docs/architecture.md)
- [HTTP API reference](https://github.com/nwjang/psychosis-guard/blob/main/docs/http-api.md)
- [Configuration reference](https://github.com/nwjang/psychosis-guard/blob/main/docs/configuration.md)
- [Examples](https://github.com/nwjang/psychosis-guard/tree/main/examples/): `quickstart_mock.py` (no key), `quickstart_openai.py`, `client_openai_sdk.py`
- [Changelog](https://github.com/nwjang/psychosis-guard/blob/main/CHANGELOG.md)

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](https://github.com/nwjang/psychosis-guard/blob/main/CONTRIBUTING.md) and the
[Code of Conduct](https://github.com/nwjang/psychosis-guard/blob/main/CODE_OF_CONDUCT.md). Changes to the `clinical:` text of a pack
(intervention wording, judge and rewriter prompts) need sign-off from a mental-health
professional before they are merged.

## License

Apache License 2.0. See [LICENSE](https://github.com/nwjang/psychosis-guard/blob/main/LICENSE) and [NOTICE](https://github.com/nwjang/psychosis-guard/blob/main/NOTICE). This is an
independent clean-room implementation, architecturally inspired by NVIDIA
NeMo Guardrails but containing no NeMo source code.
