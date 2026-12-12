# Round 21 - the prefill budget at the window edge

Written 2026-12-12, before the measurement. Round 20 made the served graph equal
the verified graph and handed the campaign its first new instrument result: the
frozen reader no longer reads 0.000, it exits 3 because the served session's
window guard refuses the protocol's 1135-token prompt against 1024. Two
questions decide what the next engineering round must be:

1. How long does a prefill cost per token once the session is long? The two
   measured points are the 8-token chat frame (prefill 20768.4 ms at round 19,
   16544.2 ms at round 20 - 2.07 s/token) and the 8.94 s/token decode step.
2. Is the 3600 s request budget the blocker, or is it only the 1024-token
   window? That arithmetic decides whether the next round lifts the window or
   attacks the prefill I/O.

## The round

Serve one request whose chat frame is 256 text tokens (259 frame tokens: user
marker, content-text marker, 256 text ids, end marker) at `max_tokens: 1`,
and read the server's own `ds4-profile` prefill number. Then do the reader's
arithmetic with the measured rate.

## Predictions, with the witness that decides each

P1. **The prefill rate holds in 1.5-3.0 s/token at 259 tokens.** Witness: the
`prefill=` field of the `ds4-profile [ok]` line, and the wall time. Basis: the
8-token frame prefill was 2.07 s/token on a warm page cache; the expert bytes
per token are the same 3.85 GB, and if the drive rather than the GPU dominated
the rate would be 11 s/token - the measured 2.07 says the page cache is serving
the re-reads.
The predicted prefill for 259 tokens is 390-780 s.

P2. **The 3600 s budget is not the blocker; the window is.** With P1's rate,
the protocol's prefill is 1135 x 1.5-3.0 s = 1700-3400 s and its 128 decode
steps are 128 x 8.94 s = 1144 s: total 2844-4544 s. The lower half of that band
fits the budget, the upper half does not. The window guard refuses the request
before either number is spent, so the round reports both the measured band and
the decision it implies: a window lift makes the reader's protocol runnable
when the rate is below ~1.9 s/token, and a prefill I/O cut is required when it
is above.

## Falsifiers

- F1: a measured rate above 6 s/token - then the prefill alone exceeds the
  3600 s budget and time is a second blocker, not only the window.
- F2: a refusal at 259 tokens - the guard is smaller than the code says; the
  round reports the guard's actual boundary instead.
- F3: a completion that does not return (server fault, decode fault) - the
  round records the failure, not a rate.

## What this round does not claim

It does not lift the window, does not change the prefill mechanism, and does not
claim a KPI. It measures the one number that decides which of those two the next
round must do.
