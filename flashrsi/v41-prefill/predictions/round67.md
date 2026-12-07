# v41-prefill round 67 -- prediction (written before measuring)

**Pairs 3 and 4, the two round 63 prescribed and the lease could not hold.** The chip
freed and the lease now runs to 14:20:50Z, 240 minutes, so both fit in one go rather
than one per turn. Two pairs exist: ratios **0.829** and **0.906** -- the engine using
83-91% of what the device delivers on this shape.

Two harness fixes land with this round, both proven to fire rather than written:

- `leased_run.sh` refused when the chip was held (exit 2) and now **passed** with 240
  minutes against a 25-minute requirement, so its pass-through path -- recorded as
  unproven in round 66 -- is proven.
- `probe_device.py` **certifies itself**: it times every read, counts cache hits rather
  than assuming F_NOCACHE prevents them, computes the rate from device reads only, and
  ABORTS above a residency threshold. Round 64 inferred a 7% cache overstatement and
  round 65 retracted it; both happened *after* a number was reported. The abort path
  fires (exit 3 on a threshold set to refuse) and the normal path reads 603.5 MB/s at
  residency 0.000.
- `probe_after` is gone from the design, per round 64: a probe taken after a run cannot
  be a device reading whatever flag it sets.

## Prediction

- metric: **mean ratio over pairs 3 and 4**. magnitude **+0.87**, band 0.78-0.96.
- the deciding secondary: **relative spread of all four ratios**. At or below 0.10 the
  shortfall is one number near 13% plus noise; above 0.10 it is genuinely variable and
  **no single figure describes it**. The two existing ratios already differ by 0.089, so
  this is on a knife edge and that is deliberate.
- I am predicting a **band, not a per-run point**. Round 63 recorded that my per-run
  point forecasts failed twice running -- 280 against 236.0, then 241 against 267.3 --
  while the registered band hit both times. No point forecast this round.
- falsifiers, meanings fixed now:
  - **mean above 0.96**: the shortfall is under 4%, too small to be worth a lever, and
    **the read-rate axis closes for the third time** -- having been opened on two pairs.
  - **mean below 0.78**: the shortfall exceeds 22%, larger than anything measured, and
    the first two pairs understated it.
  - **four-point spread above 0.20**: the ratio is the wrong summary and the next
    measurement must carry per-run covariates, not another pair.
  - **any `probe_device.py` abort**: that pair is void and the residency assumption from
    round 65 has changed, which would matter more than the ratio.
- not claimed: that four pairs locate the shortfall. They size it. Round 60 showed the
  strided shape does not account for it, and round 51's lesson stands -- a shortfall is
  not a lever until per-run instrumentation pairs a cause to a run.
