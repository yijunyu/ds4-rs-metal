# v41-prefill round 42 -- prediction (written before reading the run's kprof)

Is the relocated cost **the same read**, and is prefill therefore device-bound?

## The ratio that may close the question

Round 41, both measured, same run:

| | |
|---|---|
| GPU work a layer | **38 ms** |
| device read a layer | **5,400 ms** (3.42 GB at 0.59-0.63 GB/s) |
| ratio | **140x** |

No scheduling hides a 5.4 s read behind 38 ms of compute, and no lookahead depth
helps when the reader is 140x behind the consumer. If this holds, the campaign's
original device-bound reading was right, my round 31 overturn was wrong, and the
lever space is only two items: **read fewer bytes, or get more bandwidth.**

## Why this is a prediction and not a conclusion

Round 39 taught this exact lesson twice over: an arithmetic agreement can be the
real signal (6.9 vs 7.0 s was) **or** a coincidence (148.77 GB / 591.68 s = 251 MB/s
was, and I believed it for a round). The difference has to come from an independent
check, not from the agreement being close.

So the check re-uses **round 37's own metric**, measured again under the flag.

## Prediction

- metric: summed pool-fill time as a fraction of `4_ffn_moe` wall -- **the identical
  metric round 37 measured at 0.039**. magnitude **0.85**, band 0.70-1.00.
- the logic: if the relocated cost is the *same read*, then moving it out of an
  untimed `madvise` and into the timed `fill_layer` must make the timer see it. A
  jump from 0.039 to >=0.80 on an unchanged instrument is the strongest available
  test of "same work, different place".
- secondary: `4_ffn_moe`'s host share stays near 0.99. The read is host time
  whichever thread performs it, so this should NOT move.
- falsifiers, meanings fixed now:
  - **below 0.40**: the relocated read does *not* account for the stage, so there is
    a third consumer of the time that neither the madvise profile nor the pool timer
    has seen, and round 43 samples again rather than reasoning.
  - **at or above 0.80 AND the stage wall roughly unchanged against the madvise
    arm**: device-bound is established by two independent instruments plus a
    sampling profile, and the campaign's KPI target must be re-derived from device
    bandwidth rather than from an engine-gap assumption. **The target has already
    been re-based once; this would re-base its justification.**
  - **the stage wall materially LOWER than the madvise arm**: then detaching the
    hint *is* a win, the 140x ratio is not the whole story, and round 43 runs the
    ABA to size it -- but only then, because a single arm cannot carry it against a
    54% spread.
- not claimed: that device-bound means the target is unreachable. That inference
  needs the bytes-per-token arithmetic and the chunk-size lever, which is a separate
  round. **A wall is a measurement, not a verdict on the goal.**
