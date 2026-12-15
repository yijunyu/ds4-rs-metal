# Round 57 - the bench walks its pool in order; the router does not

Written 2026-12-15, before the code change and before any measurement.

Numbered 57: 56 is recorded, and no prediction file above 56 exists.

## What round 56 retired

The bench was taken to the engine's scale and did not reproduce the engine:

| pool | no ballast | 45 GB ballast (105.5 GB footprint, 56 MB free) |
|---|---:|---:|
| 1,401 MB | 59.63 GB/s | 58.80 GB/s |
| 11.2 GB | 59.80 | 59.83 |
| 40.0 GB | 59.58 | 22.63 |
| 70.0 GB | 38.99 | **24.14** |

So a working set larger than the engine's own, under a footprint that left 56 MB
of free pages, costs **1.61x** - and the engine is **4-6x** below even that. The
compressor never engaged (0.37 GB physical, swap unmoved), so this was a
footprint test and not a compression test, but the conclusion does not depend on
which of the two it was: neither reaches 3.9-5.8 GB/s.

## The one variable the bench has never varied

Every arm so far advances the pool cursor by `SEL`: command buffer k reads
buffers `8k .. 8k+7`, so consecutive command buffers touch **adjacent 43.8 MB
regions**. That is the best case for DRAM row locality, for the TLB, and for
anything that prefetches.

The engine does not do that. It draws 8 routed experts out of 7,234 `(layer,
expert)` pairs, scattered over 69 GB, with a reuse distance of about 19 tokens
(round 44: 49,152 draws over 7,234 distinct pairs). Same kernel, same 8
dispatches, same 76.31 MB per command buffer - **different order**.

There is a quantitative anchor for this reading that the campaign has never
used: the engine's own warm-up token, when the tier held only 3.8 GB and the
draws were therefore confined to a small pool, ran the expert encoder at
**4.830 ms per command buffer = 15.8 GB/s**. Same kernel, same tier, same 100%
hits, 3.9x faster than the 74.9 GB tier. If order is the mechanism, a random
walk over 3.8 GB should land near 15.8 GB/s and a random walk over 70 GB near
3.9-5.8.

## The measurement

`INK_ORDER=rand` draws each command buffer's 8 buffer indices from an LCG over
the pool instead of taking the next window; the pre-walk stays sequential so
every arm is still timed on written pages, and nothing else changes. Arm
`N=694` (3.80 GB) is added so the 3.8 GB tier has an exact counterpart.

Two runs of the same binary, same `reps=9`: `INK_ORDER=seq` (the round-56
control, re-taken in the same session) and `INK_ORDER=rand`.

## Predictions, with the witness that decides each

P1. **Random over 3.80 GB lands at 10-20 GB/s**, bracketing the engine's
    measured 15.8 GB/s at the same tier size. Witness: the `N=694` row in the
    random run.

P2. **Random over 40 GB falls to 6-15 GB/s** against the sequential 59.58.
    Witness: the `N=7308` pair.

P3. **Random over 70 GB falls to 3.0-6.0 GB/s**, the engine's band, against the
    sequential 38.99. Witness: the `N=12788` pair.

P4. **At 43.8 MB (N=8) the two orders agree within 1.2x**, because a 44 MB pool
    is smaller than any cache whose behaviour the order could change. Witness:
    the `N=8` pair.

P5. **Numerics are unchanged at every N in both runs**: rel 0.000e0, cos
    1.000000000, no arm self-unstable.

## Falsifiers

- F1: random at 70 GB stays >= 15 GB/s. Then access order is not the mechanism
  either, and what is left is the engine's dispatch structure - 24 dispatches
  per command buffer at 3.18 MB each, against this bench's 8 at 5.47 MB - which
  the next round builds and times directly.
- F2: random at 70 GB falls below 2 GB/s. Then the bench overshoots the engine
  and the mechanism is a mixture; report the curve rather than the endpoint.
- F3: Metal returns a nil buffer, or the process is killed.
- F4: any arm disagrees numerically or is self-unstable; that arm's timing is
  void.

## What this round can and cannot decide

It can decide whether the 4-6x is address order, which is the last purely
mechanical candidate before the engine's dispatch structure. It cannot move the
KPI: no engine code changes, and the KPI carries at 0.486.

If P3 holds, the campaign's next lever is a kernel that tolerates a random
working set - more outstanding loads per thread, or a smaller per-draw footprint
- and the ceiling question (4.10 tok/s at 37.6 GB/s) becomes 4.10 x (3.9-5.8 /
24.1) if the engine cannot be moved off random order.
