# Round 31 - put the prefetch off the critical path, and keep mincore off it entirely

Written 2026-12-13, before the edit and before any KPI run.

Round 30's gate answered its own question and paid for it. It called `mincore` on the hot
path - twice per cache miss, over the slice's 640 pages - to decide whether a prefetch was
needed. That is 74,876 calls per request (~585 per token) and round 30's first measured run
puts them at **~6.3 ms each**: host side **473.8 s of 798.98 s** (3.7 s/token against round
29's 2.08 s), the median step at **6,242.03 ms** instead of 4,167.92 ms, and the residency
unchanged at 88.8%. `mincore` and the GPU's page faults are contending for the same file
mapping, so the inspection cost more than the readahead it saved.

Round 29's decomposition still stands: with an unconditional `MADV_WILLNEED` the step is
~2.08 s of GPU wait plus ~2.08 s of host time, and the host time is the call itself
(~3.5 ms for a mostly-resident slice), not the bytes. So the call has to leave the
critical path, not be gated on it.

## The round

1. A dedicated prefetch thread per decode session with a bounded (256), non-blocking
   queue: the hot path does a `try_send` of `(addr, len)` and continues; the thread issues
   `MADV_WILLNEED`. A full queue drops the request - the GPU's fault path is the fallback.
2. The per-miss `mincore` gate is removed (`INKLING_EXPERT_PREFETCH=gated` restores round
   30 for A/B; `=0` disables prefetch, `=sync` restores round 29).
3. The residency sampler stops walking whole slices: it probes **8 single pages** spread
   over each slice, every 8th draw, so the instrument costs microseconds instead of
   milliseconds.

## Predictions, with the witness that decides each

P1. **Correctness unchanged.** Probe rel <= 5e-5, cosine >= 0.999999, argmax equal at all
     twelve positions; the 1,150-row window comparison at global rel <= 5e-6; the 4-token
     frame returns the identical four tokens.

P2. **The host term collapses and most of the step with it**: host side **<= 0.2 s per
     token** (round 30: 3.7 s), the median step at **2.6-3.4 s**, i.e. **0.29-0.38 tok/s**.
     Witness: the decode stats line (wait / wall / advises) and the reader's three
     `step(engine)` values.

P3. **Every request stays inside 3,600 s.**

P4. **The queue keeps up**: at 585 requests per token and ~3.5 ms of issue each, the thread
     needs ~2.05 s per token; `advises` should therefore be within 10% of the miss count
     rather than dropping at the queue's bound. If `advises` falls well below the misses,
     the thread is the bottleneck and the prediction is wrong about which cost is which.

## Falsifiers

- F1: median step >= 4.0 s - the call is not 3.5 ms of issue but a synchronous read, so the
  thread falls behind, the queue drops, and the GPU faults as in round 28. The next lever
  would then be fewer prefetches (a router-level hint), not a different thread.
- F2: probe, window comparison or frame changes.
- F3: reader exit 3 (bind, timeout, transport).
- F4: median step <= 2.4 s (KPI >= 0.417) - the band is refuted low.
- F5: `advises` below 50% of the misses - the queue is the new bottleneck (see P4).

## What this round does not claim

Not the target: the top of the band (0.38 tok/s) is 17x below 6.49. Not a change to the
expert bytes (3.85 GB/token against a 0.40 GB/s USB volume), not a change to the 1,188
single-kernel command buffers of the non-expert path, and not a claim that the 1.27 s
fully-resident floor moves - this round only removes a host call that sits in front of it.
