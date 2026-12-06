# v41-prefill round 30 -- prediction (written before measuring, 2026-12-06)

Round 29's gate, re-taken with an instrument that does not perturb or bias.

## What round 29 cost and what it bought

Both of its pre-registered falsifiers fired: the busy fraction came back 19.2%,
under the 0.4 broken-instrument threshold, AND the KPI came back 248.4, which is
-4.8% off the family mean of 260.9 and outside the +-2.2% band -- a thread
spinning at up to 1 kHz for a whole run cost ~4.8% of the measurement it was
there to explain.

What it bought is a diagnosis rather than a number. The cumulative series decays
monotonically -- 100.0 / 43.3 / 19.2 / 13.8 / 11.4 / 9.3 -- and the **100.0% at
the first report point is during SEEDING**, which reads back-to-back with no GPU
work. So the instrument CAN report a high value; the defect is bias, not failure,
and the bias direction matches the mechanism exactly: in seeding only the reader
threads compete and the sampler keeps up, while during prefill the GPU work plus
32 readers plus Metal's own threads starve it, and a delayed tick still
increments the denominator.

**The 19.2% would have flattered the hypothesis under test** -- 81% idle is a
bigger lever than the 34% predicted. That is why it is discarded rather than
banked: a bias running the SAME way as the hypothesis raises the bar for
believing the number, it does not lower it.

## Design

No sampling and no thread. `fetch_add` returning 0 designates the thread that
OPENS a busy interval; `fetch_sub` returning 1 designates the one that CLOSES
it. Both designations are unique because the atomic returns the prior value, so
what is accumulated is the exact union of the intervals during which at least
one expert read was outstanding. The denominator is a real clock whose epoch is
set at the FIRST expert read, so model load cannot inflate it.

Two counters and two clock reads per read, against a read that takes
milliseconds. There is no thread to starve and nothing to perturb, which is the
second defect fixed as well as the first.

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: I/O busy fraction during the first prefill pass -- read at the report
  point where `reads` reaches 33024, not the whole-run figure, which mixes in
  decode. magnitude **0.66**, realised band 0.50-0.80. Unchanged from round 29,
  because the hypothesis has not changed and re-deriving it after a void
  measurement would be fitting.
- falsifiers, unchanged and still binding:
  - **at or above 0.9**: reads ARE continuously outstanding, the device genuinely
    gives ~490 MB/s for this pattern, and per the v5 stop clause the campaign
    closes FOR GOOD. This is the outcome that costs me the hypothesis, so it is
    the one I must not argue my way out of.
  - below 0.4: still suspect, but for a different reason now -- with sampling
    gone, a low figure would have to mean `PREAD_INFLIGHT` is not tracking the
    reads, so the check is that seeding reads 0.95-1.00, which round 29 measured
    at 100.0% and which the new instrument must reproduce. **If seeding does not
    come back near 1.00, the instrument is wrong and the prefill figure is void,
    whatever it says.**
  - KPI outside the family's +-2.2% of 260.9: the edit still perturbs, and the
    reading is void again. Note the family is now seven readings and does NOT
    include round 29's 248.4, which is excluded as instrument-perturbed rather
    than averaged in.
- not claimed: that a low busy fraction is fixable, nor that seeding's own rate
  settles the question. Seeding is a 100%-duty phase, so if continuity were the
  whole limit it should hit 638-740 MB/s -- rounds 24 and 26 measured cold
  seeding at 468-530 MB/s and round 27 at 667 MB/s with madvise off. Those are
  not comparable with each other: round 25 established that seeding time measures
  cache history, because its 39.7 GB FITS in 137 GB of RAM. It is a lead to
  design around, not evidence.
