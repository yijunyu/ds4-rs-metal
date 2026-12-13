# Round 34 - the wait is the context, not the experts: measure the curve

Written 2026-12-13, before the instrument is run.

Rounds 27-33 changed the expert path five ways and the wait did not move:

| round | change | hits | miss bytes/token | wait/token |
|---|---|---:|---:|---:|
| 31 | prefetch on a thread | 23.8% | ~3.1 GB | 3.78 s |
| 32 | cache 384 -> 4,096 slots | 78.3% | ~0.87 GB | 3.83 s |
| 33 | bind by copying instead of wrapping the mmap | 58.7% | ~1.9 GB | 3.13-3.52 s |

One number is always available for comparison and is always different: the
**prompt length**. Every sub-2 s step this campaign has recorded - round 28's
8-token frame (1,270 ms), round 31's 4-token frame (1,249 ms), round 32's
24-token witness (1,676 / 1,721 ms) - ran on a **10-token** prompt. Every ~4 s
step ran on the **1,135-token** protocol. The expert path is not what separates
them, because it is the same expert path in both.

## The instrument

One server process, no-copy bind (the measured default), 4,096 slots, 24 greedy
tokens per request, four requests in a fixed order:

| # | prompt | tokens (expected) | purpose |
|---|---|---:|---|
| 1 | fixture[:40] | ~10 | the short-context anchor |
| 2 | fixture + fixture[:2000] | 1,135 | the protocol's own context |
| 3 | fixture[:1200] | ~300 | the middle point that fixes the slope |
| 4 | fixture[:40] | ~10 | a repeat of #1, so drift is visible |

The slope of `step(engine)` against the server-reported `prompt=...tok` is the
per-context-token cost; the intercept is the context-free cost. Both are read off
the same process within one hour, so the machine state is shared.

## Predictions, with the witness that decides each

P1. **The step is affine in the context with a ~2 ms/token slope**: step(10) =
     1.6-1.8 s, step(300) = 2.2-2.7 s, step(1,135) = 3.7-4.1 s, slope 1.8-2.2 ms
     per prompt token, intercept 1.3-1.6 s. Witness: the four profile lines.

P2. **The expert term is small at every length**: hit rate 55-75%, host side
     0.2-0.3 s/token, command-buffer wait tracks the step (wait = step - host),
     so the wait's growth between #1 and #2 is context work and not I/O.

P3. **The repeat (#4) lands within 10% of #1** - if it does not, drift dominates
     and every slope in this campaign is unsafe.

## Falsifiers

- F1: slope < 0.5 ms/token - the context is not the term, and the 4 s protocol
  step comes from something that is neither the experts nor the context.
- F2: step(1,135) <= 2.5 s - the witness disagrees with the reader's own 4.0 s,
  so machine state, not context, is what the reader measures.
- F3: step(10) >= 2.5 s - the 1.25 s "floor" was never a floor.
- F4: the curve is not monotone (step(300) > step(1,135)) - the instrument is
  confounded by drift and the round is inconclusive, not a measurement.

## What this round does not claim

Not a KPI round: no code changes and no reader run, so the KPI carries at round
32's 0.245 tok/s. It claims only where the 4 s goes. If P1 holds, the next lever
is the attention path over 1,135 positions (the non-expert 1,188 single-kernel
command buffers), not the experts, not the drive, and not the bind - and the
target's 154 ms/token would need that path an order of magnitude cheaper.
