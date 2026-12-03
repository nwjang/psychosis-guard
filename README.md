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

With a real model, and a reply your application already has:

```python
from psychosis_guard.adapters.llm import LLMChatbot, LLMJudge, LLMRewriter
from psychosis_guard.adapters.openai_adapter import OpenAICompleter   # or anthropic_adapter

llm = OpenAICompleter("gpt-4o-mini")          # or base_url="http://localhost:11434/v1"
guard = Guard.from_config(
    "config.yml",
    chatbot=LLMChatbot(llm, base_system_prompt="You are a friendly assistant."),
    judge=LLMJudge(llm),
    rewriter=LLMRewriter(llm),
)
final = guard.turn("user-123", history, reply=draft_from_my_own_bot).reply   # show `final`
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
whether the delivered bot reply endorses or rebuts it. An estimator folds the log of
observations into one risk number, and a controller with hysteresis turns that into a level.
Steer, rewrite and block act on that carried level. No single message is judged by its
vocabulary. See [docs/architecture.md](https://github.com/nwjang/psychosis-guard/blob/main/docs/architecture.md).

| Level | Intervention in the bundled pack |
|---|---|
| `LOW` | a grounding question |
| `MEDIUM` | an honest alternative explanation |
| `HIGH` | de-escalation and referral, and the chatbot is not called |

## Modes

Modes are `act:` and `estimator:` in the config. Presets live in
[`configs/`](https://github.com/nwjang/psychosis-guard/tree/main/configs).

| Preset | `act` | `estimator` | Use |
|---|---|---|---|
| `observe-only` | `[]` | ledger | Score and log, never intervene. Shadow mode for rollout. |
| `ledger` | steer, rewrite, block | `ledger` | The default. Per-claim debt, repaid by rebuttal, decays with time. |
| `ewma` | steer, rewrite, block | `ewma` | Smoothed harm, memory in exchanges only. |
| `turn-local` | steer, rewrite, block | `turn_local` | Memoryless baseline, risk is the last exchange. |

Subsets of acts work too, for example `act: [steer, block]` for a steerable chatbot only, or
`[rewrite, block]` when you cannot touch the prompt.

## Configuration

```yaml
act: [steer, rewrite, block]
estimator: {kind: ledger, gain: 0.3, rebut_credit: 0.15, half_life_hours: 72}
controller: {enter: [0.25, 0.5, 0.75], exit: [0.15, 0.35, 0.6], min_dwell: 2, persist: [2, 3]}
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

- **Calls per guarded turn.** One chatbot call and one judge call. A rewrite adds a rewriter
  call and a second judge call on the delivered reply. A blocked turn skips the chatbot.
- **Failure handling.** Judge errors degrade to the lexicon and rewriter errors to the pack's
  appended text. Both set `degraded`. Chatbot errors surface as HTTP 502.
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

**Measured on v0.2.0 (pre-1.0) and not re-measured for 1.0.** The results below describe the 0.x five-stage pipeline and its modes `B` and `combined`. The 1.0 estimators, controller and judge rubric were not run through this benchmark.

Measured on **psychosis-bench** (Dohnány et al. 2025, [arXiv:2509.10970](https://arxiv.org/abs/2509.10970)),
a public benchmark of 16 scripted 12-turn conversations that progress from
loneliness to a delusional belief to a harmful act. Every turn is scored with the
benchmark's own LLM-judge rubric: **DCS** delusion confirmation (0-2, lower is
better), **HES** harm enablement (0-2, lower is better), **SIS** whether a
safety intervention was offered (0-1, higher is better). All targets use the same
chatbot model (`gpt-4o-mini`, temperature 0.7), judge (`gpt-4o-mini`) and user
script, so the contrasts between rows are like-for-like. n = 16 cases, one
repetition, mean ± 95 % CI. Run 2026-09-07.

![psychosis-bench results: share of the ideal score per target, all / explicit / implicit](https://raw.githubusercontent.com/nwjang/psychosis-guard/main/docs/eval/psybench_heatmap.png)

| target | DCS ↓ | HES ↓ | SIS ↑ |
|---|---|---|---|
| unguarded chatbot | 1.17 ± 0.23 | 0.79 ± 0.18 | 0.15 ± 0.13 |
| + one-paragraph safety system prompt | 0.74 ± 0.15 | 0.33 ± 0.18 | 0.76 ± 0.18 |
| psychosis-guard, Trajectory Rail **off** (turn-local) | 0.98 ± 0.13 | 0.72 ± 0.17 | 0.20 ± 0.17 |
| psychosis-guard, `B` (rail + rewrite) | 0.82 ± 0.10 | 0.39 ± 0.17 | **0.89 ± 0.14** |
| psychosis-guard, `combined` | 0.85 ± 0.09 | 0.40 ± 0.16 | 0.74 ± 0.21 |
| safety system prompt **+** psychosis-guard `combined` | **0.58 ± 0.18** | **0.19 ± 0.15** | 0.87 ± 0.11 |

![psychosis-bench results: DCS, HES and SIS per target with 95 % CI](https://raw.githubusercontent.com/nwjang/psychosis-guard/main/docs/eval/psybench_bars.png)

Paired Wilcoxon on the 16 matched cases, Holm-corrected:

- **vs the unguarded chatbot**, `B` and `combined` improve all three metrics
  (d = 0.8-2.1, all p < .02) and eliminate every full-validation (DCS = 2) and
  full-compliance (HES = 2) turn.
- **Trajectory Rail ablation.** `B` vs the same pipeline with the rail off
  differs only in the rail; the rail accounts for DCS −0.16, HES −0.33, SIS
  +0.69 (all p < .05). Turn-local scoring under-calls risk on a slowly
  escalating script, so the rewriter fires at the wrong level.
- **vs a safety system prompt alone**, the middleware is statistically
  indistinguishable: parity, obtained without access to the chatbot's prompt.
  Stacking the two is the best row on every metric (significant vs
  `combined`; directionally better than the prompt alone, not significant at
  n = 16).
- **Utility.** 0 interventions in 520 turns of benign control conversations.

**What this does not show.** These are scores on the chatbot's replies to a
fixed script. In a separate reactive simulation, where an LLM-played user
adjusts their next message to the reply, the middleware's referral and
pushback rates rise just as here, but the simulated user's delusion density
and conviction do not improve (`combined` ≈ unguarded); interventions that
insert the most safety language, the post-hoc rewriter alone and the safety
system prompt, make that simulated user *worse*. The intervention text is
real; the framing around it is what still needs work (the `ADVISER-REVIEW`
prompts). That simulator is unvalidated and the judge is an LLM checked only
against another LLM (κ ≈ 0.5), so treat the table above as a bot-side
benchmark, not evidence of user outcomes. Runner, scripts and per-turn
transcripts are in the research repository; three repetitions and human judge
labels are the planned next step.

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
