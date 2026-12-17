# Subjects and health

Operators read liveness and config from `/healthz`, inspect a subject's state, and erase it.

## Sub-features
- `health` `GET /healthz` returns `status, version, acts, estimator, pack, review_status, chat, judge`.
- `subject-get` `GET /v1/subjects/{id}` returns `level, risk, n, since, detail` (per-claim debt); 404 if unknown.
- `subject-delete` `DELETE` returns 204, then `GET` is 404.

## Driving it with curl
After a turn for subject `x`: `curl $PGV_URL/v1/subjects/x`, then `curl -X DELETE`, then `curl` again for 404.

## Gotchas
- `/healthz` is public even with `PG_AUTH_TOKEN`; `/v1/*` is not.
- Retention is enforced on read and by `psychosis-guard purge --older-than DAYS`; a subject who never returns is only removed by purge.
