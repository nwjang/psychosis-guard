# Security policy

## Supported versions

The latest minor release on the `main` branch receives fixes.

## Reporting a vulnerability

Please do **not** open a public issue for security problems. Use GitHub's private
vulnerability reporting on this repository, or contact the maintainers directly.
Include a minimal reproduction and the affected version. You will get an
acknowledgement within a few days.

## Deployment notes

- Set `PG_AUTH_TOKEN` on any server reachable beyond localhost; `/healthz` stays
  public by design and does not leak credentials.
- The server never logs message contents at `INFO`; enable `DEBUG` only in trusted
  environments.
- The guard stores no message text. Per subject it keeps one entry per exchange (claim
  ids, held and stance values, flags, the level and acts), in memory by default or in a
  sqlite file when `store.kind: sqlite`. Entries older than `store.retention_days` are
  ignored on read and removed by `psychosis-guard purge`, and `DELETE /v1/subjects/{id}`
  erases one subject.
- Provider credentials are read from environment variables and are never returned
  by any endpoint.
