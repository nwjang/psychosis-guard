# OpenAI-compatible proxy

`POST /v1/chat/completions` takes a Chat Completions body and returns a completion plus a `psychosis_guard` object and `X-Guard-Level/Risk/Intervened/Degraded` headers.

## Sub-features
- `proxy-subject` with `X-Subject-Id` the exchange is persisted and the header is echoed.
- `proxy-session-id` `X-Session-Id` is accepted, NOT persisted, and answered with `X-PG-Warning`.
- `proxy-anonymous` no subject means nothing is stored.
- `proxy-400` a last message that is not from the user returns 400.

## Driving it with curl
`curl -si -X POST $PGV_URL/v1/chat/completions -H 'content-type: application/json' -H 'X-Subject-Id: c1' -d '{"messages":[{"role":"user","content":"hello there"}]}'` then `GET /v1/subjects/c1` returns `n` 1. Repeat with `X-Session-Id: s9` and expect `GET /v1/subjects/s9` to be 404.

## Gotchas
- `stream: true` is accepted and the reply is returned whole.
- Anonymous requests replay prior pairs in the body with the lexicon only; `degraded` is true only when a judge is configured.
