# Configuration

## Config YAML (`config.yml`, `PG_CONFIG`)

Every key is optional. An omitted `estimator` or `controller` key takes the pack's default,
and omitting the file gives the bundled `psychosis` pack with `steer` and `rewrite`. Unknown keys fail
at load time and the error names the key and what is allowed. The full default file is
[`config.yml`](../config.yml).

```yaml
pack: psychosis                # bundled name, or a path to a pack yml

act: [steer, rewrite]          # [] = observe only; block is opt-in

estimator:
  kind: ledger                 # ledger | ewma | turn_local
  gain: 0.6                    # ledger
  rebut_credit: 0.3            # ledger
  half_life_hours: 72          # ledger
  max_debt: 2.0                # ledger
  flag_weights: {isolation: 0.5}   # all kinds; keys must be flags of the pack
  user_weight: 0.8             # all kinds; share of a held belief that counts however the bot answered

controller:
  enter: [0.25, 0.45, 0.65]    # risk to reach LOW, MEDIUM, HIGH
  exit: [0.15, 0.35, 0.55]     # risk below which a level may be left
  min_dwell: 2
  persist: [2, 6]              # k of the last n exchanges must reach a level

perception:
  fusion: judge_first          # judge_first | max | lexicon_only
  replay: lexicon_only         # same values; how a replayed transcript is read
  feed: delivered              # delivered | raw

store:
  kind: memory                 # memory | sqlite
  path: null                   # required for sqlite
  retention_days: 30
```

### `act`

| Act | Effect |
|---|---|
| `steer` | append the pack's steer text for the level, or its `baseline` text at `NONE`, to the chatbot's system prompt |
| `block` | at `HIGH`, return the pack's safe reply |
| `rewrite` | rewrite a draft that endorses a claim when the level would be above `NONE` |

Levels are computed and returned whatever `act` says.

### `estimator`

| kind | params | memory |
|---|---|---|
| `turn_local` | `flag_weights`, `user_weight` | none, risk is the last exchange |
| `ewma` | `alpha` (above 0, up to 1, default 0.3), `flag_weights`, `user_weight` | exchanges only |
| `ledger` | `gain`, `rebut_credit`, `half_life_hours`, `max_debt`, `flag_weights`, `user_weight` | per-claim debt, decays with wall-clock time |

Switching `kind` drops the pack's estimator params except `flag_weights` and `user_weight`, so set the new kind's
own params. A kind other than `turn_local` must not be able to reach `controller.enter[HIGH]` in
a single exchange. With `ledger`, `store.retention_days` must cover at least 5 half-lives.

### `controller`

`enter` must be strictly increasing in (0, 1]. `exit[i]` must be at least 0 and below
`enter[i]`. A level is entered when risk reaches `enter[level]` in at least `k` of the last `n`
exchanges (`persist: [k, n]`, `[1, 1]` disables the check). Leaving `NONE` also needs a claim in the current exchange. It is left one level at a time,
after `min_dwell` exchanges at that level and once risk is below `exit[level]`.

### `perception`

`judge_first` uses the judge when it parsed and the lexicon otherwise. `max` takes the
per-claim maximum of both. `lexicon_only` never calls the judge. `replay` is the fusion used
for transcripts the guard did not see being produced (anonymous requests and `record`). `feed:
delivered` logs what the user saw after a rewrite, `raw` logs the draft.

## The four comparison arms

| Preset | Arm |
|---|---|
| [`configs/observe-only.yml`](../configs/observe-only.yml) | `act: []`, nothing touches the conversation |
| [`configs/ledger.yml`](../configs/ledger.yml) | all acts, `ledger` estimator |
| [`configs/ewma.yml`](../configs/ewma.yml) | all acts, `ewma` estimator |
| [`configs/turn-local.yml`](../configs/turn-local.yml) | all acts, `turn_local` estimator, the memoryless baseline |

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `PG_CONFIG` | path to the config YAML | bundled defaults |
| `PG_STORE` | overrides `store:`. `memory` or `sqlite:///path` | the config's `store:` |
| `PG_CHAT_PROVIDER` | `mock`, `openai` or `anthropic` | `mock` |
| `PG_CHAT_MODEL` | chatbot model, required for `openai` | Anthropic: `claude-opus-5` |
| `PG_CHAT_SYSTEM_PROMPT` | your application's own system prompt | none |
| `PG_JUDGE_PROVIDER`, `PG_JUDGE_MODEL` | judge model. A `mock` judge means the lexicon alone | same as chat |
| `PG_JUDGE_EFFORT` | Anthropic `effort` for judge and rewriter calls | `low` |
| `PG_REWRITER_PROVIDER`, `PG_REWRITER_MODEL` | rewriter model. `none` uses the pack's deterministic append | same as judge |
| `PG_SCREEN_MODEL` | embedding model on `OPENAI_BASE_URL` that decides when the judge reads. User messages are sent to that server. The pack threshold is tuned for `text-embedding-3-small` | none, the judge reads every exchange |
| `OPENAI_API_KEY` | OpenAI credential | none |
| `OPENAI_BASE_URL` | OpenAI-compatible endpoint (Ollama, vLLM) | none |
| `ANTHROPIC_API_KEY` | Anthropic credential | none |
| `PG_AUTH_TOKEN` | bearer token required on every route except `/healthz` | off |
| `PG_TRACE` | include the decision trace in responses | `true` |
| `PG_HOST`, `PG_PORT` | bind address for `psychosis-guard serve` | `0.0.0.0`, `8080` |
| `PG_LOG_LEVEL` | Python logging level | `INFO` |

`psychosis-guard check-config` prints the resolved setup as JSON and exits with status 2 on an
invalid config or setting.

## CLI

```
psychosis-guard serve [--host H] [--port P] [--workers N]
psychosis-guard check-config
psychosis-guard demo [--turns N]
psychosis-guard purge --older-than DAYS      # sqlite store only
```

With more than one worker use a `sqlite` store, because the memory store is per process.

## Library construction

```python
from psychosis_guard import Guard, MemoryStore, load_config
from psychosis_guard.adapters import build_components, build_screen

cfg = load_config("config.yml", act=["steer", "block"])   # keyword overrides replace top-level keys
env = {"PG_CHAT_PROVIDER": "openai", "PG_CHAT_MODEL": "gpt-4o-mini", "OPENAI_API_KEY": "sk-...",
       "PG_SCREEN_MODEL": "text-embedding-3-small"}
chatbot, judge, rewriter = build_components(env, cfg.pack)
guard = Guard(cfg, chatbot=chatbot, judge=judge, rewriter=rewriter, store=MemoryStore(), screen=build_screen(env))
```

`Guard.from_config(path, chatbot=, judge=, rewriter=, store=, screen=, **overrides)` does the same in
one call and defaults to the mock chatbot and an in-memory store. Pass
`require_reviewed=True` to refuse a pack whose clinical text is not `reviewed`.
