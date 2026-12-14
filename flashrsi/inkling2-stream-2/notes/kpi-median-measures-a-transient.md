# The KPI's median lands on a transient, and round 40's +0.209 does not survive it

Written 2026-12-14, from the committed records only. No measurement was taken for
this note and no round is claimed by it.

## The two reader series, side by side

| round | configuration | steps_ms (3 runs) | median | KPI |
|---|---|---|---:|---:|
| 38 | `EXPERT_CACHE=4096`, pin 80 GB | [8423.00, **3150.79**, 1799.21] | 3,150.79 | 0.317 |
| 40 | `EXPERT_CACHE=0`, pin 80 GB | [6305.07, **1902.02**, 1778.95] | 1,902.02 | 0.526 |

Run 3 of round 38 is **1,799.21 ms**. Run 3 of round 40 is **1,778.95 ms**. They
are **1.1% apart**. The two configurations reach the same warm steady state.

## What that does to the claim

Round 40 records `delta 0.209` - the KPI going 0.317 -> 0.526, a 1.66x - and
attributes it to turning the LRU off. On the warm steady state the same change is

```
0.556 tok/s  (1/1.79921 s)   ->   0.562 tok/s  (1/1.77895 s)     = +0.006
```

so **+0.209 is 35x the effect the steady state supports**. What the LRU actually
changed is how fast run 2 finishes repaying run 1's cold fill, not where the
decode settles.

## Why the protocol produces this

The charter takes the **median of three runs**. Round 39 had already established
that "run 2's 3.15 s was repaying run 1's cold fill" - i.e. run 2 is a point on a
decaying curve, not a steady state. With a three-run series whose first run is
cold and whose second is still warming, **the median IS run 2**: the protocol
systematically reports the transient and systematically discards run 3, the only
run in the steady state.

This is not a defect of round 40. It is a defect of the KPI's estimator, and it
applies to every round measured with it - including round 38's 0.317. Round 34
already recorded the symptom ("the KPI's own spread is as large as the effects
being claimed"); this note names the cause.

## What would fix it

Three candidates, cheapest first; all are charter changes, so none is this
note's to make:

1. **Report run 3, or the last of n, instead of the median** - the steady state is
   what a served engine delivers on turn three of a conversation. One line, no
   extra GPU time.
2. **Extend to five runs and take the median of the last three** - costs two more
   runs (~1 hour at the protocol length) and makes the estimator robust rather
   than merely different.
3. **Report the series, the fitted asymptote and n/se, not a scalar** - the last
   three records (rounds 39, 40, 41) all carry `n: null, se: null`, so `crsi`
   has been emitting `no_uncertainty` on each of them. A KPI with a 3.3x
   run-to-run spread cannot be summarised by one number without one.

Until one of them lands, any round whose delta is smaller than the gap between
run 2 and run 3 (currently ~120 ms, i.e. ~0.035 tok/s) is not distinguishable
from where the median happened to fall.

## What is NOT in question

The pin tier itself is real and large. Round 37 measured 100% hits and zero
reads across requests, and run 3 went from the ~4.0 s of rounds 31-33 to
~1.79 s. That 2.2x is visible in the steady state, not only in the median. The
narrow claim this note refutes is the 0.317 -> 0.526 step attributed to the LRU.
