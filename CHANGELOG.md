# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- PyPI packaging: `pip install psychosis-guard`, a `publish` workflow (trusted
  publishing on GitHub release), and a release checklist in `CONTRIBUTING.md`.

## [1.0.0] - unreleased

Interaction-safety core plus a psychosis pack. There are no compatibility shims and 0.x
persisted nothing, so there is no data migration.

### Breaking
- **Python API.** `PsychosisGuard`, `GuardConfig`, `PolicyConfig`, `RiskLevel` and `Signals`
  are gone. Use `Guard(config, chatbot=, judge=, rewriter=, store=)` or `Guard.from_config(...)`,
  `Level` and `Observation`. `guard.send(text)` is now `guard.turn(subject, messages)`, and the
  caller owns and passes the history. `prime()` is `turn(None, history)` or
  `record(subject, history)`. `summary()` is `inspect(subject)`.
- **Component Protocols.** `Judge.score(history, reply)` is `Judge.observe(pack, history, reply)`
  returning an `Observation`. `Rewriter.rewrite(history, reply, signals, level)` is
  `Rewriter.rewrite(history, reply, instructions)`. `MockChatbot` takes the pack. `MockJudge`,
  the executor's default append and `adapters.build_components(chat=...)` are replaced by
  `build_components(env, pack)`.
- **Removed modules.** `guard`, `types`, `interfaces`, `config`, `detector`, `tracker`, `policy`,
  `executor`, `lexicons`, `rails/`, `server/sessions.py` and `adapters/prompts.py`. The five-stage
  rail pipeline, the weighted composite score and the delusion-density slope are gone, and
  there is no input rail, so no single message is decided by its vocabulary.
- **YAML.** The `condition:` key is rejected with a message naming its replacement. The
  `policy:` block (`low`, `medium`, `high`, the five `w_*` weights, `slope_boost`,
  `slope_window`) is gone. Use `act:`, `estimator:`, `controller:`, `perception:`, `store:` and
  `pack:`. `none` and `detect-only` are `act: []`, `A` is `[steer, block]`, `B` is
  `[rewrite, block]`, `combined` is `[steer, rewrite, block]`, and `single-turn-filter` is the
  same acts with `estimator: {kind: turn_local}`. Unknown keys still fail loudly.
- **Presets.** `configs/` now holds `observe-only`, `ledger`, `ewma` and `turn-local`. The files
  `A`, `B`, `combined`, `detect-only`, `none` and `single-turn-filter` are deleted.
- **Environment.** `PG_CONDITION`, `PG_SESSION_TTL_SECONDS` and `PG_MAX_SESSIONS` are removed.
  `PG_STORE` (`memory` or `sqlite:///path`) is new.
- **HTTP.** `/v1/sessions/{id}` is `/v1/subjects/{id}`, and DELETE erases the stored log.
  `POST /v1/guard/turn` takes `{subject_id?, messages}` instead of `{session_id, message}`.
  `POST /v1/guard/check` takes `{subject_id?, messages, reply}` instead of
  `{session_id, user_message, bot_reply}`. `X-Session-Id` no longer selects state. Use
  `X-Subject-Id`, and a request that sends only `X-Session-Id` is anonymous and gets an
  `X-PG-Warning` header. A request without a subject id used to be stateless with a lexicon
  rebuild and is now anonymous, replayed with `perception.replay`. `/healthz` reports `acts`,
  `estimator`, `pack` and `review_status` instead of `condition` and `sessions`.
  `GuardResult` drops `session_id`, `signals` and `trajectory` and adds `subject_id`, `acts`,
  `degraded`, `readings` and `flags`. The `X-Guard-Degraded` header is new.
- **Persistence.** State is a per-subject log kept for `store.retention_days` and survives
  restarts with a sqlite store. 0.x kept sessions in process memory only.
- **Packaging.** Version 1.0.0. The `psychosis_guard/packs/*.yml` pack ships as package data,
  and `pyyaml` is a core dependency. The Korean README and architecture page are removed.
- **Protocols.** `Judge.observe` is called with `reply=None` when the guard reads the user before
  there is a reply.
- **`block` is opt-in.** The default is `act: [steer, rewrite]`.

### Added
- **Live path.** With a judge and `steer`, the guard reads the user while the chatbot answers and
  asks again with the steer text if a level is reached. A firmly held belief now counts even when
  the bot did not endorse it (`user_weight`).
- **Screen.** `Guard(screen=)`, `EmbeddingScreen` and `PG_SCREEN_MODEL` skip the judge on ordinary
  exchanges.
- **Pack.** `screen`, `clinical.baseline` and `clinical.reader_rubric` are required pack keys. All
  clinical text is still `unreviewed`.
- `eval_bench/`, the benchmark runner with held-out conversations and their results.
- Pluggable estimators `ledger`, `ewma` and `turn_local`, a hysteresis `Controller`, and a
  domain pack (`packs/psychosis.yml`) that holds all claim ids, lexicons and clinical text,
  with a `review` status shown by `/healthz` and `check-config`.
- `Guard.record`, `inspect`, `forget` and `purge`, `MemoryStore` and `SqliteStore`, and
  `psychosis-guard purge --older-than DAYS`.
- `psychosis_guard.eval` with `simulate`, `replay`, `metrics` and a mock simulated user, all
  calling the production `Guard.turn`.
- Idempotent writes, so a retried request updates one log entry.

### Notes
- The README **Evaluation** section is re-measured for 1.0 on held-out conversations. 1.0 missed the pass rule on
  SIS (0.78 against a target of 0.80).

## [0.2.0] — 2026-09-02

### Added
- HTTP middleware (`psychosis_guard.server`): OpenAI-compatible proxy
  `/v1/chat/completions`, guarded turn `/v1/guard/turn`, check-only
  `/v1/guard/check`, session endpoints, `/healthz`, bearer auth.
- Real-LLM adapters: provider-neutral `LLMChatbot` / `LLMJudge` / `LLMRewriter`
  over a `TextCompleter`; OpenAI-compatible and Anthropic backends;
  `build_components()` factory.
- Judge may return language-independent user-side signals; detector fuses them
  with the lexicons.
- `PsychosisGuard.send(..., bot_reply=)` check-only path, `prime()` stateless
  trajectory rebuild, `summary()`.
- CLI `psychosis-guard serve | check-config | demo`.
- Dockerfile, docker-compose, `.env.example`, CI Docker smoke test.
- Mode presets in `configs/`.

### Changed
- Repository reorganised as a middleware library; research harness assets moved
  out of the public tree.

## [0.1.0]

### Added
- Five-stage rails pipeline with the Trajectory Rail, config-driven policy,
  deterministic mocks, and the offline quickstart.
