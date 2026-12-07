# v41-prefill round 62 -- prediction (written before measuring)

**The paired design round 59 prescribed, and round 61 went around.** One pair, not
four: the lease runs to 10:11:47Z and it is 09:04Z, so exactly one probe-run-probe
fits. **This is row 1 of 4 and it cannot establish a correlation.** It is launched
anyway because the metric below is testable at n=1.

## The metric that works at n=1

Not correlation -- **the ratio of the engine's achieved read rate to the device's
concurrent capability.** If the engine simply gets whatever the device is giving at
that moment, the ratio is constant and the KPI's modes ARE the device's modes.

Recomputing the two existing points this way, which I had not done:

| | engine read rate | same-window probe | ratio |
|---|---|---|---|
| high mode (KPI 287.7) | **591 MB/s** | ~600 (round 60) | **0.985** |
| low mode (KPI 252.6) | **523 MB/s** | ~557 (round 61) | **0.939** |

Both near 1. That is already strong evidence the modes are the device's, and it is
why round 60's "unequal distance from the bare pattern" was an artefact of comparing
across windows -- retracted in round 61.

## Prediction

- metric: `engine read rate / probe-before rate` for this pair. magnitude **+0.96**,
  band 0.88-1.04.
- derivation so it can be checked: engine read rate = 147.06 GiB / (0.931 x prefill
  seconds), using round 55's clean-normalised 93.1% madvise share.
- falsifiers, meanings fixed now:
  - **ratio below 0.88**: the engine leaves more than 12% of the device's concurrent
    capability on the table, which is an engine-side lever **above** the 13.9% mode
    split and therefore gradable -- and it would reopen the read-rate axis that rounds
    43-45 closed and round 60 re-certified.
  - **ratio above 1.04**: the engine beats a bare strided read, which would mean the
    probe's access shape is not the engine's -- 256 random 4 MiB regions is my guess at
    the engine's pattern, not a measurement of it, and that guess would be wrong.
  - **the probe-before and probe-after differ by more than 4%**: the device moved
    *during* the run, so this pair cannot be attributed either, and the design needs
    probes interleaved through the run rather than bracketing it.
- not claimed: that one pair settles the attribution. Four pairs were prescribed; the
  lease allows one. **What one pair can do is falsify the constant-ratio hypothesis,
  and that hypothesis is the whole reason to believe the modes are environmental.**
