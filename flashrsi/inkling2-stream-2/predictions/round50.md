# Round 50 - was the bench measuring a cached working set? Sweep past the SLC

Written 2026-12-14, before the code change and before the measurement.

Numbered 50, and it runs BEFORE round 49, which is written but not yet measured.
Round 49's argument rests on rounds 45 and 47, and this round can invalidate
both. An instrument whose baseline may be wrong is tested before it is used.

## Where this comes from

Round 48's record names it: the round-47 bench binary, re-run under the same
25.0 of 26.6 GB of swap and the same 9.4 GB resident `ld` that polluted the
reader, still reported **36.08-40.75 GB/s**. So the host can do 37 GB/s right
now and the engine's 6.1 GB/s is not general host pressure. Then:

> "The bench's 76 MB also fits in the SLC cache, which the engine's 69 GB cannot,
> so the 6-8x that rounds 45 and 47 have been attributing to the engine may be
> the difference between a cached working set and a compressed one."

**That is a real gap in my own instrument and the objection is correct as
stated.** Round 45 did run a cache control - one 5.47 MB buffer bound eight
times was replaced by eight distinct buffers, 76.31 MB in total, and the rate
moved 37.03 -> 37.01 GB/s. That control rules out reuse WITHIN one slice. It
does not rule out the whole 76.31 MB sitting in this host's system level cache,
which is the hypothesis now on the table. The control answered a smaller
question than the one it was taken to answer - the failure mode my own memory
note calls "a control validates the pipeline, not the question".

## What is at stake

If the bench's 37.6 GB/s is an SLC figure rather than a streaming figure:

- rounds 45 and 47 did not establish a "5.9-8.2x engine penalty"; they compared
  a cached working set against an uncached one;
- `notes/replan-the-denominator-and-the-kpi-set.md`'s first ceiling - 9.167 GB
  at 37.6 GB/s = 4.10 tok/s - is computed from the wrong rate, and the real
  ceiling is lower, perhaps far lower;
- round 49's premise that a resident tier would run at 37.6 GB/s is unfounded,
  and its P2 arithmetic has no anchor.

If the rate is flat out to a working set several times the SLC, all three stand
and the engine's gap remains to be explained.

## The change

One further sweep in `expert_matvec_bench`, no engine change, no shared file
touched: the **working-set sweep**. The shipping `expert_matvec_iq2xxs_s8` runs
over a pool of N distinct 5,474,304 B weight buffers, drawn round-robin so that
consecutive dispatches never revisit a buffer until the pool has been walked.

| N | working set |
|---:|---:|
| 1 | 5.5 MB |
| 8 | 43.8 MB (round 45/47's arm, for continuity) |
| 16 | 87.6 MB |
| 32 | 175.2 MB |
| 64 | 350.4 MB |
| 128 | 700.7 MB |

Each N is timed the same way as every other arm: 8 dispatches per command
buffer, two warm-up buffers discarded, median of 5, with the same bit-exact
comparison and 4 self-consistency repetitions. The pool is written once by the
host and pre-touched, so every arm starts fully resident - this sweep varies
only whether the bytes can still be in cache when they are read again.

## Predictions, with the witness that decides each

P1. **The rate falls with working-set size**: >= 32 GB/s at 43.8 MB (reproducing
    rounds 45 and 47), and **<= 15 GB/s at 350.4 MB**. Witness: the printed
    GB/s per N.

P2. **The knee is at the cache, not at the pool count**: the largest
    single-step drop lies between 87.6 MB and 350.4 MB, and the rate at 700.7 MB
    is within 15% of the rate at 350.4 MB - i.e. it flattens into a streaming
    plateau rather than falling without bound.

P3. **The plateau accounts for the engine**: the 350-700 MB rate is **within 2x
    of the engine's measured 6.1 GB/s** (round 44's warm `expert_encoder` at
    12.446-17.167 ms per command buffer over 80.18 MB). If so, the "engine
    penalty" of rounds 45 and 47 is largely an artefact of a cached bench, and
    those two records are corrected rather than extended.

P4. **Numerics unchanged**: every N is bit-exact against N = 8 on the rows it
    shares, relative max 0.0, and no arm reports self-instability across its 4
    repetitions.

## Falsifiers

- **F1**: the rate is flat within 15% from 5.5 MB to 700.7 MB. The SLC
  explanation is refuted, the bench's 37.6 GB/s stands as the kernel's real
  streaming rate, rounds 45/47 and the replan's 4.10 tok/s ceiling stand, and
  the engine's 6.1 GB/s remains unexplained - in which case round 49's residency
  instrument is the right next step after all.
- **F2**: the rate falls but stays **above 20 GB/s** at 700.7 MB. The cache
  explains part of the gap and not the engine's. Both records are then amended
  with a measured correction factor rather than retracted.
- **F3**: any N disagrees numerically or with itself. That arm is void and is
  reported void.
- **F4**: the sweep cannot allocate 700 MB of Metal buffers under the current
  25.0 of 26.6 GB of swap, or allocating them changes the host's swap figure by
  more than 1 GB. The sweep is then capped at the largest N that does not, and
  the cap is reported as part of the result.

## Why this is cheap enough to run before anything else

About 15 s of device time, no model, no server, no lease, and it is the only
round on the list that can retract two of this session's own records. Round 48
paid a full lease to discover that its premise was wrong; this one costs
fifteen seconds to discover whether mine was.

## What is NOT claimed

No KPI claim. The engine is unchanged and the KPI carries at round 43's 0.491.
This round also says nothing about WHY a large working set would be slower -
compression, SLC capacity, TLB reach and DRAM page locality all predict the same
sign - only whether the bench's baseline was measuring the machine the engine
runs on.
