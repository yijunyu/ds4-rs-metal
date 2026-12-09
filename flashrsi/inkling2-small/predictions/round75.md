# Round 75 — test the warm-up-ramp hypothesis, because it would bias the whole record

Round 74 left one thing unexplained: the same cell at t=24 read **7.05 standalone** and **6.08 as
the first cell of a three-cell invocation**. The record already names a candidate failure mode —
a first measurement absorbing a warm-up ramp — and round 74 declined to assert it untested.

**It matters far beyond that one cell.** Every thread sweep in this campaign ran as a multi-cell
invocation: binding A's 8/16/24, binding B's 16/24 and 32/48, and both dense controls' sweeps in
rounds 57–69. If the first cell is systematically depressed, every one of those curves is tilted and
the thread peaks read from them may be artefacts of ordering rather than of the hardware.

## The test, and why it is decisive now

Round 74 produced the baseline this needs: **t=32 standalone = 7.74 ± 0.14 across three fresh
processes, spread 3.1%**. So run **one invocation of `-t 32,24,32`** — the same cell first and last,
with a different one between.

- If the **first** t=32 reads near 7.74 and the **last** matches it: **no ramp**, and the t=24 gap is
  something else.
- If the **first** t=32 reads materially below the **last** one: **ramp confirmed**, and it is a
  within-invocation paired comparison, which is stronger than comparing across processes.

## Prediction

**The ramp is real but small: first t=32 at 7.2–7.6, last t=32 at 7.6–7.9, a gap of 3–8%.**

Point estimate for the gap: **5%**. Confidence **0.5** — deliberately low, because round 74 just
refuted a mechanism I had asserted from two points and I am now predicting another one from two.

| outcome | reading |
|---|---|
| **F1 gap 3–8%, first lower** | ramp confirmed and modest. Every multi-cell sweep in the record is tilted, the thread peaks need re-reading, but the KPI figure is unaffected because it came from standalone invocations |
| **F2 gap under 2%** | **no ramp.** The 14% t=24 gap is NOT ordering, and it stays unexplained — which is the honest state, not a failure |
| **F3 gap above 8%** | a large ordering effect. The controls' 8.66x anomaly and their opposite binding preferences would then both need re-examining, since both were read off multi-cell sweeps |
| **F4 first HIGHER than last** | the opposite of a ramp — a decay, consistent with the 190.6 GB working set losing residency as a run proceeds. Would make long sweeps progressively pessimistic |

**F3 is the branch with teeth**, because the controls' anomaly is one of this campaign's loudest
unexplained findings and it was measured entirely in multi-cell invocations.
