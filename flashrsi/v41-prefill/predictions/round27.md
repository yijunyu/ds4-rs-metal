# v41-prefill round 27 -- prediction (written before measuring, 2026-12-06)

Candidate (a), confirmed mechanism: the serial `madvise(MADV_WILLNEED)` loop is
doing all the device I/O, one expert at a time.

## The measurement chain

Three readings, none of them a guess:

1. **`madvise(MADV_WILLNEED)` BLOCKS on macOS.** Probed on 256 MB windows of the
   model past the 138 GB mark, which earlier `dd` work showed is uncached:
   madvise alone takes 479 / 477 ms = **560 / 563 MB/s**, after which touching
   every page costs 0.5 ms. With the advice skipped, demand faulting the same
   cold window costs 984 / 964 ms = **273 / 278 MB/s**. So WILLNEED is a
   synchronous page-in, and it is single-threaded.
   (The first probe wrote its own file and so measured warm pages at 24777 MB/s;
   its "BLOCKED" verdict was empty and was not used.)
2. **The engine's preads do not touch the device.** Round 26's counter, on a pass
   where `distinct` tracked `reads` 1:1 so every read was a FIRST touch, measured
   2237-4874 MB/s per read -- 3-6x the device rate. The bytes were already in RAM.
3. **The rates match.** A prefill moves 147 GB in ~300 s = **490 MB/s**, against
   the serial madvise's measured **560 MB/s**. The ~32 parallel pread threads
   contribute almost nothing to wall clock: 442 GiB at 2414 MB/s is 196 s of
   SUMMED thread time across the whole run, about 1% of wall at that concurrency.

So the parallelism is wasted. `ensure` issues a serial madvise over every pending
expert, which performs the I/O at single-thread rate, and the 32 threads then
copy from RAM.

## Design

`DS4_EXPERT_MADVISE=0`, already in the tree and already in the built binary, on
the KPI -- not on seeding time, which round 25 proved measures cache history
because its 39.7 GB fits in 137 GB of RAM. The KPI reads 148.77 GB, 1.09x RAM,
so it is self-flushing, and its measured repeatability is +-2.2% over five
readings (254.7 / 259.9 / 261.2 / 263.3 / 266.0, mean 261.0).

At +-2.2%, a predicted move of this size needs no averaging, so this is a single
arm against the established family rather than an A/B. One arm, ~22 minutes.

## Prediction

CHANGE round, so magnitude and delta are both CHANGES, per the rule adopted after
round 24.

- metric: KPI. direction UP. magnitude **+98**, realised band +50 to +130.
- derivation: the device gives 740 MB/s on this access pattern with parallel
  readers. 147 GB at 740 MB/s is 199 s against today's ~300 s, so prefill goes
  292.7 -> ~195 ms/token and the KPI 263.3 -> ~361. The target is 324, so if the
  mechanism is right this round CLEARS it.
- **mechanism canary, pre-registered:** the instrument's mean per-read bandwidth
  must FALL to roughly the device rate, ~740 MB/s or below, because the preads
  would now be doing the device I/O themselves. If the KPI improves while
  per-read bandwidth stays near 2400 MB/s, the gain is NOT from this mechanism
  and the explanation above is wrong even though the number moved.
- falsifiers:
  - KPI inside +-2.2% of 261.0: madvise is not on the critical path after all,
    and the 490-vs-560 match is a coincidence. Candidates (b)-(d) return, and
    note (c) survives in its narrow form -- a lock held for the DURATION of each
    I/O is invisible warm and binding cold.
  - KPI REGRESSES past -2.2%: the 32 preads cannot parallelise the device, so the
    740 MB/s benchmark does not transfer to this code, and the serial readahead
    was buying more than it cost. Then the ceiling is near where it already is.
  - generated text changes by a byte: correctness stop. Skipping advisory
    readahead must not change what is read, and if it does, the span bookkeeping
    is wrong rather than the speed being free.
  - `declined` leaves 0 or `taken` stops matching 3 x experts: the arm disarmed
    the path it means to measure and is INVALID, not negative.
- not claimed: that 740 MB/s is reachable. It is the benchmark's figure for one
  fd per thread; this code shares one descriptor, so the narrow form of (c) could
  cap the gain below the band without refuting the mechanism.
