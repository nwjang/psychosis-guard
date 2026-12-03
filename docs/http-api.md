# HTTP API

Base URL `http://<host>:8080`. Interactive docs at `/docs`. If `PG_AUTH_TOKEN` is set, every
route except `GET /healthz` needs `Authorization: Bearer <token>` (`401` otherwise).

The server holds no conversation state. The caller sends the whole `messages` list on every
call. Per-subject state lives in the store (`memory` or `sqlite`).

## Subjects

A **subject** is a stable id for one person. State persists per subject and across
conversations, so the id must never be shared between people.

| Route | Subject comes from |
|---|---|
| `POST /v1/chat/completions` | `X-Subject-Id` header, else body `user`, else anonymous |
| `POST /v1/guard/turn`, `POST /v1/guard/check` | body `subject_id`, else `X-Subject-Id` header, else anonymous |

An anonymous request persists nothing. The trajectory is rebuilt in memory from the
`messages` the client sent and read with the lexicon only (`perception.replay`). `degraded` is
`true` when a judge was configured but not used.

`X-Session-Id` is not a subject id. On `/v1/chat/completions` it is only mixed into the
idempotency key, so a retry of the same request updates one log entry instead of adding
another. A request that sends it also gets an `X-PG-Warning` response header saying it is not
persisted.

## `GET /healthz`

Public. Liveness and the resolved setup.

```json
{"status":"ok","version":"1.0.0","acts":["block","rewrite","steer"],"estimator":"ledger",
 "pack":"psychosis@1","review_status":"unreviewed","chat":"openai","judge":"openai",
 "disclaimer":"..."}
```

## `POST /v1/chat/completions`

OpenAI-compatible proxy. The body is a Chat Completions request. `messages` entries may have
string or content-part `content`. Roles other than `user` and `assistant` are dropped.
`model` is echoed back and `user` is the fallback subject id. Other fields are accepted and
ignored, including `stream` (the reply is returned whole).

Response: a chat completion plus a `psychosis_guard` object holding every `GuardResult` field
below except `reply`. Headers:

| Header | Value |
|---|---|
| `X-Guard-Level` | `NONE`, `LOW`, `MEDIUM` or `HIGH` after this exchange |
| `X-Guard-Risk` | risk in [0, 1], three decimals |
| `X-Guard-Intervened` | `1` if any act ran, else `0` |
| `X-Guard-Degraded` | `1` if perception fell back to the lexicon, else `0` |
| `X-Subject-Id` | the subject used, when there was one |
| `X-PG-Warning` | only when `X-Session-Id` was sent |

## `POST /v1/guard/turn`

```json
{"subject_id": "user-123", "messages": [{"role": "user", "content": "..."}]}
```

The guard calls the configured chatbot and returns a `GuardResult`. `subject_id` is at most 256
characters and `messages` needs at least one entry.

## `POST /v1/guard/check`

```json
{"subject_id": "user-123", "messages": [{"role": "user", "content": "..."}], "reply": "draft from your bot"}
```

Bring your own reply. `messages` ends with the user turn and gives the judge its context. The
draft is perceived and rewritten if the config allows it. `GuardResult.reply` is what the user
should see. `reply` is at most 64000 characters. At `HIGH` the draft is replaced by the pack's
safe reply.

## `GuardResult`

| Field | Type | Meaning |
|---|---|---|
| `subject_id` | string or null | subject used, null if anonymous |
| `reply` | string | final reply to show |
| `intervened` | bool | any act ran |
| `acts` | string[] | sorted, from `steer`, `rewrite`, `block` |
| `level` | string | level after this exchange |
| `pre_level` | string | level carried into it, which decided steer and block |
| `risk` | float | estimator risk in [0, 1] |
| `degraded` | bool | a judge was wanted but the lexicon answered |
| `readings` | object[] | `{claim, held, stance}` as perceived on the delivered reply |
| `flags` | string[] | pack flags present, such as `isolation` |
| `trace` | string[] or null | decision trace, null when `PG_TRACE=false` |

## `GET /v1/subjects/{id}`

```json
{"subject_id": "user-123", "level": "NONE", "risk": 0.3624, "n": 1, "since": 1796214368.4,
 "detail": {"debt.chosen": 0.225}}
```

`n` is the number of retained exchanges, `since` the unix time of the first, and `detail` the
estimator's own breakdown. `404` if nothing is stored for the subject.

## `DELETE /v1/subjects/{id}`

Erases the subject's log. `204` on success, `404` if there was nothing to erase.

## Errors

| Status | Cause |
|---|---|
| `400` | the last message is not a non-blank user message |
| `401` | missing or wrong bearer token |
| `404` | unknown subject |
| `422` | the body fails validation |
| `502` | anything raised during the turn, such as the chatbot failing. The body carries only the exception type. |
