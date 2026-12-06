# v41-prefill round 22 -- prediction (written before measuring, 2026-12-06 ~15:1xZ)

## What rounds 18-21 already settled, without a new run

The 64.6% has two readings, and the data in hand decides between them:

    seeding, round 18   40.0 GB /  84.8 s = 472 MB/s = 63.7% of device
    seeding, round 20   89.7 GB / 185.9 s = 483 MB/s = 65.2%
    full prefill, mean 148.77 GB / 311 s  = 478 MB/s = 64.6%

Seeding is pure I/O -- it reads bias-ranked experts and fills slots, with no GPU
work -- and it lands at the SAME efficiency as a prefill that also computes.
Under reading (a), "the reads already run at device rate and 110 s of the 311 s
is un-overlapped compute", seeding would have to hit 740 MB/s. It does not. So
(a) is refuted and the bottleneck is the READ PATH itself: the engine gets ~65%
of what a plain `os.read` loop gets from the same file.

No round was needed for that. What a round IS needed for is the denominator.

## The question

740 MB/s was measured with ONE reader. That is a single-stream figure, and
CEILING.md used it as though it were the device ceiling, concluding that 409 is
"unreachable on this storage by any engine change". **Concurrency is an engine
change.** If the T7 Shield gives materially more to several readers at once,
that conclusion was over-strong and every floor derived from it moves.

## Design

Five arms, equal volume (768 slices of 4.46 MB = 3.42 GB each), disjoint random
offsets drawn from the 138-156 GB tail, `F_NOCACHE` on every descriptor, threads
with separate fds:

    N=1, N=2, N=4, N=8, N=1

The trailing N=1 brackets the series, so it is both the drift control and the
contention canary -- another lane's `ds4-server` is resident at 103 GB and reads
the same T7, which this round records rather than assumes away.

## Prediction

- magnitude **+1.35** -- the N=4 over N=1 throughput ratio.
- N=1 near 740, N=2 near 950, N=4 near 1030, N=8 near 1030 MB/s: USB 3.2 Gen 2
  is a ~1.05 GB/s wire, so the link saturates by 4 readers and 8 adds nothing.
- falsifiers, in order of what each would mean:
  - the ratio is under 1.10. Then 740 MB/s IS the device ceiling, the engine's
    64.6% is a real engine gap worth 1.54x, CEILING.md's 201 s floor stands, and
    this contract's 324 target is correctly placed.
  - the ratio is 1.30 or more. Then the single-stream number was NOT the ceiling
    and **CEILING.md's central claim was over-strong**: it should have read
    "unreachable at single-stream device rate", not "by any engine change". The
    floor becomes 148.77 GB over the concurrent rate -- at 1.0 GB/s that is
    149 s = 410 saved -- which would make the ORIGINAL 409 target marginally
    reachable and this contract's 324 too soft. I would then have to say that
    the ceiling analysis I committed two hours ago was wrong in the direction
    that flattered my own conclusion, and re-cut the target a third time.
  - the two N=1 arms disagree by more than |N4 - N1|: the other lane's reader is
    contending the device. VOID for contention, not evidence about concurrency.
  - any arm exceeds 2000 MB/s: that is RAM, not the T7. Void for caching.
- the campaign KPI is not read this round; recorded as a non-numeric delta, not
  as a "0" no instrument tested.
