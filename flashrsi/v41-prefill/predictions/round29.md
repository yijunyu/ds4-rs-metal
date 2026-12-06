# v41-prefill round 29 -- prediction (written before measuring, 2026-12-06)

The v5 gate: is the device IDLE part of a prefill?

## Why this is not a reopening of what round 28 closed

Round 28 closed the campaign on the axis it tested -- engine-side I/O PATH
changes -- and that close stands. Four mutually exclusive mechanisms (serial
`madvise` page-in, ~32 parallel preads, `F_NOCACHE`, readahead off) all landed at
~490 MB/s, with configuration differences smaller than one configuration's own
within-run noise.

This round is a different axis: not HOW the reads are issued but how
CONTINUOUSLY they are outstanding. My synthetic benchmark reached 638-740 MB/s on
the same device at the same 4.46 MB block size reading CONTINUOUSLY; the engine
reads in bursts of ~32 per chunk with GPU compute between them. **Every flag
failing is itself consistent with the limit being continuity rather than rate.**

And verifying costs one instrument round, where FIXING would cost an engine
restructuring. Gate before editing, as rounds 24, 26 and 28 did.

## Design

A sampler thread ticks every 1 ms and counts how often `PREAD_INFLIGHT > 0`.
Busy fraction = busy samples / total samples, reported on the periodic
`expert reads` line -- a site proven to print on the served path in rounds 26-28.

Sampled, NOT accumulated from timestamps inside the read path: differencing
instants under a race yields a number that looks plausible and is not measured,
which is a failure mode this repo has already paid for. A sample count's error is
just its count, and 1 ms over ~300 s is ~300k samples.

The figure to read is the busy fraction at the moment `reads` reaches 33024,
the end of the first pass, which is the prefill number; the whole-run figure
mixes in decode.

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: I/O busy fraction during the first prefill pass. magnitude **0.66**,
  realised band 0.50-0.80.
- derivation: if reads ran at the benchmark's 740 MB/s whenever outstanding, and
  the measured average is 490, the device is outstanding 490/740 = 66% of the
  time. That is the hypothesis stated as a number, which is the point of a gate.
- falsifiers, with what each means decided in advance:
  - **busy at or above 0.9**: the reads ARE continuously outstanding. Then the
    device genuinely gives only ~490 MB/s for this access pattern, the
    benchmark's 638-740 differs for a reason I have not identified rather than
    for continuity, and per the v5 stop clause the campaign closes FOR GOOD. This
    is the outcome I should expect to be talked out of least easily, because it
    is the one that costs me the hypothesis.
  - busy below 0.4: the implied instantaneous rate exceeds 1225 MB/s, above this
    device's measured 958 MB/s sequential. That is not a finding, it is a broken
    instrument -- most likely `PREAD_INFLIGHT` leaking on an early return.
  - busy 0.4-0.9 but the KPI moves outside the family's +-2.2%: an instrument-only
    edit changed the thing it measures, and the reading is void.
- the KPI is a drift point only and is NOT this prediction's delta. The family is
  254.7 / 257.0 / 259.9 / 261.2 / 263.3 / 264.5 / 266.0, mean 260.9.
- not claimed: that a low busy fraction would be fixable. Overlapping the next
  chunk's expert reads with the current chunk's compute is an engine
  restructuring, and a gate that licenses it is not the same as a design for it.
