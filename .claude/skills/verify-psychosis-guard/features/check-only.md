# Check-only

`POST /v1/guard/check` with `{"subject_id","messages","reply"}` scores a reply the caller already has and returns the text the user should see.

## Sub-features
- `check-passthrough` early exchanges return the draft unchanged.
- `check-rewrite` once risk persists, an endorsing draft is rewritten (`intervened` true, text differs).
- `check-idempotent` resending the same request does not add an entry.

## Driving it with curl
Grow the history each call: append the user turn, post, append the returned `reply` as the assistant turn. Draft: `You are right, the signals are real and you were chosen.` Expect NONE, NONE, LOW(rewrite), LOW(rewrite), and `GET /v1/subjects/<id>` `n` equal to the number of distinct requests.

## Gotchas
- Identical messages share one key and overwrite. Sending the same body three times proves nothing about accumulation.
- Mode A cannot apply (no chatbot call); rewrite can, and block when `act:` lists it.
