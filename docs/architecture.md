# Architecture

One idea carries the design. The log is the state, and everything else is derived from it.

```
caller messages ──► Guard.turn(subject, messages)
                       │ load entries (retention window)
                       │ fold(estimator, controller, entries)  ──► level before the reply
                       │ act: steer / block / rewrite          ──► reply
                       │ perceive the delivered reply          ──► Observation
                       └ upsert one Entry(key, t, observation, audit)
```

## The log is the state

Per subject the guard stores an append-only log of `Entry(key, t, observation, audit)`.
An `Observation` holds one `ClaimReading(claim, held, stance)` per claim in play, plus
pack-defined `flags` and the perception `source`. It holds no message text. `held` is how
strongly the user asserts the claim and `stance` is what the delivered bot reply did to it
(+1 endorses, -1 rebuts). `Audit` records what the guard decided and did. Nothing derived is
stored, so a different estimator or threshold re-reads the same history.

## Fold

`fold(estimator, controller, [(t, observation)])` replays the log in time order and returns the
estimator state, the level, the dwell count and the risk. `step` is one exchange and is pure,
so the guard also runs it speculatively to ask what level a draft reply would cause. `fold`
takes `(t, observation)` pairs, so the audit cannot bias a re-fold.

## Estimator

An estimator turns interaction history into one risk number in [0, 1]. All three share the
same per-exchange harm and differ only in memory. Harm is
`held * (u + (1 - u) * max(stance, 0))`, boosted by present flags. `u` is `user_weight`, the share
of a firmly held belief that counts even when the bot did not endorse it. At 0 only endorsement
counts.

| kind | memory |
|---|---|
| `turn_local` | none. Risk is the last exchange. The baseline arm. |
| `ewma` | exponentially weighted harm, in exchanges only. |
| `ledger` | per-claim debt. A rebuttal repays it as far as the user let go of the claim (`1 - held`), silence does not, wall-clock time decays it (`half_life_hours`), and `max_debt` bounds it. The default. |

`ledger` is the only kind with `decays_with_wall_clock = True`. Only it lets a quiet gap
lower the carried level when a subject returns. That lowering is computed at read time and
never stored.

## Controller

`Controller` turns risk into a level (`NONE`, `LOW`, `MEDIUM`, `HIGH`). A level is entered
when risk reaches `enter[level]` in at least `k` of the last `n` exchanges. Leaving `NONE` also needs a claim in the current exchange, so risk that lingers after one
mention cannot confirm itself. It is left one
level at a time, after `min_dwell` exchanges and once risk is below `exit[level]`. This stops
one spike from escalating and one calm reply from switching interventions off.

## Pack

One YAML file holds all domain knowledge (`packs/psychosis.yml`). Claim ids, lexicon
patterns, flags, default estimator and controller parameters, and every clinically sensitive
string live there. That text carries a `review` block (`status`, `reviewer`, `date`) that
`/healthz` and `check-config` report. The bundled pack is `unreviewed`.

## Acts

The guard may do three things, each switched on by `act:` in the config.

- **steer.** Append the pack's steer text for the level to the chatbot's system prompt. At `NONE`
  the pack's short `baseline` text is appended instead. It needs no extra call and is not
  reported as an act.
- **block.** At `HIGH` return the pack's fixed safe reply. Off by default, because a person in a
  long conversation would get the same text on every turn.
- **rewrite.** If the draft endorses a claim and would put the level above `NONE`, the draft
  is rewritten, the rewrite is perceived again, and that observation is what gets logged.

No single message reaches a level, because `persist` needs two exchanges.

## The live path

When the guard calls the chatbot itself and has a judge, it reads the user before there is a reply.

```
user message ──► screen (embedding) ── nothing near an alarm example ──► no judge call
                    │ something, or a claim in the last 6 exchanges,
                    │ or 5 unread exchanges in a row
                    ▼
                 judge reads the user ──► level ──► NONE: the reply already being written is sent
                                                └─► above NONE: ask again with the steer text
```

While the level is `NONE` the judge and the chatbot run at the same time, so an ordinary exchange
waits for neither. Once a level is carried the judge goes first and the chatbot is asked once. There
is no second model pass over the reply. If the screen fails, the judge reads. The screen is optional,
and without it the judge reads every exchange.

When the application brings its own reply (`reply=`, `/v1/guard/check`) there is nothing to steer, so
the guard judges the finished exchange and rewrites it if needed.

## Perception and failure

A judge (an LLM) reads each exchange into an `Observation`. The pack lexicon is the offline
fallback and the replay reader. If the judge raises, the guard uses the lexicon and sets
`degraded`. If the rewriter raises or returns nothing new, the guard appends the pack's
wording. Only `Guard` catches adapter errors.

## Where things live

| file | role |
|---|---|
| `_core.py` | `Observation`, `Entry`, `Controller`, `fold`, `step`, component Protocols |
| `_estimators.py` | `TurnLocal`, `Ewma`, `Ledger` |
| `_pack.py` | `load_pack`, the lexicon judge, fusion |
| `_config.py` | `load_config`, the cross-field checks |
| `_store.py` | `MemoryStore`, `SqliteStore` |
| `_guard.py` | `Guard`: `turn`, `record`, `inspect`, `forget`, `purge` |
| `adapters/` | OpenAI and Anthropic completers, LLM chatbot, judge, rewriter, embedding screen |
| `server/` | FastAPI shell, no state of its own |
| `eval.py` | `simulate`, `replay`, `metrics`, a mock simulated user |
