# Round 35 - the basis of P2 is refuted BEFORE the measurement

Appended 2026-12-13 22:05Z. `round35.md` is left as written, before the edit;
this is the correction, recorded where it is read forward from.

## What happened

Round 35's P2 band (step(1,135) of 1.9-2.6 s, i.e. 0.38-0.53 tok/s) was derived
from a **2,401 ms context-dependent part**, taken as

```
4,077 ms  (round 32, 1,135-token prompt, 128 generated, 78.3% hits)
- 1,676 ms  (round 32 short witness, 10-token prompt, 24 generated)
= 2,401 ms attributed to the context
```

Round 34's curve, measured inside ONE server process, refutes that subtraction
while round 35 was being implemented:

| point | prompt | step(engine) | wait/token | hit % | misses/token | residency |
|---|---:|---:|---:|---:|---:|---:|
| short_a | 14 | 5,440.09 ms | 5.30 s | 59.8 | 154.3 | 71.9% |
| proto | 1,135 | 5,087.18 ms | 4.86 s | 58.7 | 158.5 | 81.0% |

The context grows 81x and the step **falls**: a slope of **-0.31 ms per prompt
token**, against the +1.8 to +2.2 ms round 34 predicted. Round 34's F1 and F4
both fire on its own first two points.

## Why the subtraction was invalid

The two terms came from different machine states, not different contexts. The
1,676 ms witness ran on a server that had already served the 1,135-token
protocol twice, so its expert cache and the OS page cache were hot. `short_a`
is the FIRST request of a fresh process at the same short context and steps at
5,440 ms - **3.2x slower at the same context**. So the 2,401 ms was never a
context term; it is whatever separates a cold process from a warm one, and the
context cancels out of it.

This is the ratio trap this repository has already paid for once: a difference
taken across two settings cancels the constant factors, not the
load-dependent ones.

## What this does to round 35

* **P2 is expected to fail.** If the attention kernel's O(n) serial walk is not
  what carries the step - and a -0.31 ms/token slope says it is not - then
  splitting the key dimension cannot take the step from 4.1 s to 1.9-2.6 s. The
  band stands as written and will be recorded as refuted; it is not rewritten.
* **P1, P3 and P4 are unaffected** - correctness, the short-context control and
  the round-trip count are claims about the edit, not about the context.
* **The round is still worth its GPU time**, as a cheap A/B rather than as a win:
  two 24-token requests in one process at `INKLING_ATTN_SPLIT=1` and `=8`. If the
  split moves nothing, that independently confirms round 34's refutation of the
  attention path and closes it. If it DOES move the step, round 34's curve has a
  confound that its own `short_b` repeat did not catch, and the curve is what
  needs re-reading.
* The implementation and its correctness gate stand on their own: 70 in-contract
  runs, zero failures, relative max <= 8.0e-7, and two real bugs caught
  (the missing threadgroup barrier, the oversized scratch).

## The question this leaves open

With the experts refuted (rounds 31-32), the bind refuted (round 33) and the
context refuted (round 34), the ~5 s step of a 24-token request and the ~4 s step
of a 128-token one are carried by something none of the four rounds named. The
two candidates that remain measured-but-unattributed are the **1,188
single-kernel command buffers per token** (2.85-4.29 ms per round trip, and the
per-round-trip figure itself moved 50% between runs) and the **cold-to-warm
process difference** that the invalid subtraction above was actually measuring.
Neither has an instrument yet: `runner_dispatch_stats` aggregates every call
site into one number, so no round so far can say which of the 1,188 is expensive.

## Two deviations from `round35.md`, recorded rather than hidden

1. **`INKLING_ATTN_SPLIT` defaults to 1 (OFF), not 8.** The prediction named 8 as
   the default. A parallel writer shares this worktree and its rounds launch this
   same `target/release/ds4-server`, so an on-by-default kernel would have
   silently replaced the baseline of a round nobody asked to change - the exact
   failure that made v41's config D drift rounds 30-36. The A/B is unaffected:
   round 35 measures `=1` against `=8` explicitly in one process.
2. **A per-kernel wait instrument was added in the same worktree**
   (`INKLING_SITE_STATS=1`, also off by default). It attributes each command
   buffer's wait to the pipeline dispatched, including the expert encoder's own
   per-token-layer commit, and prints the split heaviest-first. It exists because
   this correction's closing question - which of the 1,188 round trips is
   expensive - cannot be asked of `runner_dispatch_stats`, which sums them. It is
   inert unless switched on and does not belong to round 35's claims.
