# The median was a sound estimator until the pin tier, and a fixed run index is not the fix

Records only. No measurement, no round claimed, no code changed. Written
2026-12-14 while round 43's reader holds the device lease, so nothing here
touches `kpi_decode_tps.py` - editing the reader while it is measuring would
leave round 43's recorded KPI and the committed script out of step.

This note CORRECTS the remedy proposed in
`notes/kpi-median-measures-a-transient.md`. That note's finding stands: round
38's and round 40's third runs are 1,799.21 ms and 1,778.95 ms, 1.1% apart, so
the recorded 0.317 -> 0.526 is worth +0.006 on the warm steady state rather
than +0.209. Its proposed first remedy - "report run 3 instead of the median" -
is refuted by the campaign's own earlier series.

## Every three-run series the SIM holds

Extracted from `sim.json` (`observed.measured[.reader].steps_ms`); eight series
in eighteen entries. `kpi` columns are the reader's own `1000 / ms`.

| series (by recorded KPI) | steps_ms | median | run 3 | kpi(median) | kpi(run 3) | run1/run3 | shape |
|---|---|---:|---:|---:|---:|---:|---|
| 0.184 | 4491.3, 5437.3, 5581.2 | 5437.3 | 5581.2 | 0.184 | 0.179 | 0.80 | rising |
| 0.203 | 4215.6, 4926.5, 5009.7 | 4926.5 | 5009.7 | 0.203 | 0.200 | 0.84 | rising |
| 0.240 | 4167.9, 4094.2, 4303.8 | 4167.9 | 4303.8 | 0.240 | 0.232 | 0.97 | mixed |
| 0.201 | 6242.0, 4584.2, 4963.3 | 4963.3 | 4963.3 | 0.201 | 0.201 | 1.26 | mixed |
| 0.249 | 4019.5, 4115.0, 3643.0 | 4019.5 | 3643.0 | 0.249 | 0.274 | 1.10 | mixed |
| 0.245 | 4077.3, 3994.3, 4349.1 | 4077.3 | 4349.1 | 0.245 | 0.230 | 0.94 | mixed |
| 0.317 (pin tier) | 8423.00, 3150.79, 1799.21 | 3150.79 | 1799.21 | 0.317 | 0.556 | **4.68** | falling |
| 0.526 (pin tier) | 6305.07, 1902.02, 1778.95 | 1902.02 | 1778.95 | 0.526 | 0.562 | **3.54** | falling |

## What this says

**A fixed run index is the wrong remedy.** In four of the six pre-pin series
run 3 is the SLOWEST or next-to-slowest run, and reporting it would have moved
those KPIs by -1.7% to -6.2% - in the pessimistic direction - while two of the
six rise monotonically, run 1 being the fastest. Against an untrended noisy
triple the median is the better of the two, which is presumably why the charter
chose it.

**What changed is the trend, not the noise.** Pre-pin the first-to-last ratio
sits in [0.80, 1.26] with no sign preference: no warm-up ramp is visible at
all. In both pin-tier series it is 4.68 and 3.54, strictly falling, and the
decay is far larger than any effect the campaign has claimed since
(+0.006 .. +0.209 tok/s). The median of a strictly monotone triple IS its
middle sample, so once the ramp exists the estimator reports the ramp.

So the defect is not "the median is a bad statistic". It is that the protocol
fixes **n = 3** and reports a **positional** statistic, which carries no test
for whether the series has converged. It was adequate while the series was
flat and became an estimator of a transient the moment the pin tier introduced
a 3.5-4.7x warm-up - with nothing in the reader able to notice the change.

## The remedy this points at

Not a different index: a **convergence criterion plus an uncertainty**.

- keep running measured runs until the last two agree within a stated
  tolerance (the pin-tier pair agree to 1.1%, so a 2-3% band converges in
  three to four runs), cap the count, and report the converged mean;
- report `n` and `se` with it.

The second half is independently owed. `crsi meta show` lists five
`no_uncertainty` signals against this campaign on 2026-12-13 alone - "verdict
improved recorded with no se/t/n: the size of the noise is unknown (a KPI with
no sampling noise declares `kpi_deterministic: true` in its charter)". Rounds
39, 40 and 41 all carry `n: null, se: null`, so every verdict since the pin
tier has been recorded without the one number that would have caught this.
The campaign has neither declared determinism nor supplied uncertainty.

## What is not in question

The pin tier itself. Run 3 fell from about 4.0-4.3 s in the pre-pin series to
1.78-1.80 s, a 2.2-2.4x that is visible in the steady state and not only in
the median. What does not survive is the attribution of a further 1.66x to
turning the LRU off.

## Method review

`crsi meta show` was read before writing this, as the charter requires before
any method change is proposed: 134 signals, 102 reviewed. Nothing was acked and
`flashrsi/meta.jsonl` and `flashrsi/meta-state.json` were left untouched, since
both carry another session's uncommitted round-43 work.
