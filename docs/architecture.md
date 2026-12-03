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
same per-exchange harm, `held * max(stance, 0)` boosted by present flags, and differ only in
memory.

| kind | memory |
|---|---|
| `turn_local` | none. Risk is the last exchange. The baseline arm. |
| `ewma` | exponentially weighted harm, in exchanges only. |
| `ledger` | per-claim endorsement debt. Rebuttal repays it, silence does not, wall-clock time decays it (`half_life_hours`). The default. |

`ledger` is the only kind with `decays_with_wall_clock = True`. Only it lets a quiet gap
lower the carried level when a subject returns. That lowering is computed at read time and
never stored.

## Controller

`Controller` turns risk into a level (`NONE`, `LOW`, `MEDIUM`, `HIGH`). A level is entered
when risk reaches `enter[level]` in at least `k` of the last `n` exchanges. It is left one
level at a time, after `min_dwell` exchanges and once risk is below `exit[level]`. This stops
one spike from escalating and one calm reply from switching interventions off.

## Pack

One YAML file holds all domain knowledge (`packs/psychosis.yml`). Claim ids, lexicon
patterns, flags, default estimator and controller parameters, and every clinically sensitive
string live there. That text carries a `review` block (`status`, `reviewer`, `date`) that
`/healthz` and `check-config` report. The bundled pack is `unreviewed`.

## Acts

The guard may do three things, each switched on by `act:` in the config.

- **steer.** Append the pack's steer text for the carried level to the chatbot's system prompt.
- **block.** At `HIGH` the chatbot is not called and the pack's safe reply is returned.
- **rewrite.** If the draft endorses a claim and would put the level above `NONE`, the draft
  is rewritten, the rewrite is perceived again, and that observation is what gets logged.

Acts read the carried level, folded from past exchanges. No single user message decides
anything by its vocabulary.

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
| `adapters/` | OpenAI and Anthropic completers, LLM chatbot, judge, rewriter |
| `server/` | FastAPI shell, no state of its own |
| `eval.py` | `simulate`, `replay`, `metrics`, a mock simulated user |
