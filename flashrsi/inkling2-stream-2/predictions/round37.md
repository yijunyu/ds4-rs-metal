# Round 37 - the pin tier on the runner: pay the expert set once per process

Written 2026-12-13, before the edit and before the measurement.

Round 36's tier filled 38.0 GB correctly, kept it, and then served **nothing**:
the second request reported the identical 5,414 hits / 3,802 misses and stepped
11.5 s against the first's 10.5 s. The counters are the clue. `gen.rs` calls
`DecodeSession::new(runner)` once per HTTP request, and the tier was a field of
that session, so every request rebuilt it and re-paid the reads and copies.

That also rewrites the campaign's own history: rounds 31-33's expert caches were
session-scoped too, so each request re-read its whole drawn set cold. Round 32's
"78.3% hit rate" was 78.3% of one request's own tokens, not a warm set. Nothing
the campaign measured ever survived a request boundary.

## The round

Move `PinTier` from `Inkling2Session` to `Inkling2DecodeRunner`, which is built
once per server process and borrowed by every session. The budget stays
`INKLING_EXPERT_PIN_GB` (default 0 = off), the bind stays no-copy, and the LRU
still serves beyond the budget. No other behaviour changes.

Witness first, at the cheap end: one process, a 10-token prompt, two identical
24-token requests. The first fills the tier for that prompt's key set; the second
is the one that decides whether a tier can outlive a request at all - the exact
question round 36 got wrong.

## Predictions, with the witness that decides each

P1. **The second request is served from the tier**: its decode line reports
     **0 misses and 0 slice reads**, the pinned bytes are **unchanged** from the
     first request's total, and its step is **<= 1.0 s** against the first's
     1.7-3.0 s. Witness: the two decode lines and the two step values.

P2. **The reader's median falls to 1.0-1.4 s (0.71-1.00 tok/s)**: run 1 pays the
     full ~73 GB of copies into the tier (step 5.5-7.0 s), runs 2-3 hit it
     (step <= 1.4 s). Every request stays under 3,600 s, the tier reports
     55-80 GB by run 2, and probe/window/frame are unchanged.

## Falsifiers

- F1: the witness's second request steps >= 1.5 s, or still reports misses - the
  tier is not process-scoped after all, or Metal copies it lazily.
- F2: the tier cannot exceed 40 GB, or the process is killed by memory pressure.
- F3: probe, window or frame changes.
- F4: reader exit 3, or a request over 3,600 s.
- F5: median <= 0.7 s - the dense graph alone measured 0.94 s at the protocol
  context, so a median below that is not this mechanism.

## What this round does not claim

Not the target: a perfect tier leaves the 0.94 s dense graph, i.e. ~1.06 tok/s,
6x below 6.49. It claims the expert term can be paid once per process, which is
the difference between 0.25 and 1.0 tok/s on this volume, and it tests the
mechanism that round 36 built in the wrong place.
