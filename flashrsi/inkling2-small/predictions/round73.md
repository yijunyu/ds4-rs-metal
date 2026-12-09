# Round 73 — close the one confound I created myself

Round 72 answered the KPI: **4.87 ± 0.11 tok/s against target 6.49, missed by 25%**. One confound
is open and it is mine. Load was **32.6** before any measurement and **77–108** during all of them,
because I drove it there.

Round 72 dismissed it by **argument**: the 4B control moved only **10%** between load 110 and load
26, while closing 4.87 to 6.49 needs **33%**. That reasoning is sound and it is still an argument.
The campaign's own rule is that an argument standing in for a measurement is the thing to fix.

## Prediction

**The low-load figure is 4.9–5.5 tok/s and the target stays missed.**

Point estimate **5.2**, band **[4.7, 5.8]**, confidence **0.8**.

| outcome | reading |
|---|---|
| **F1 4.9–5.5, target still missed** | the confound is closed and round 72's verdict stands as measured rather than argued |
| **F2 below 4.9** | load was *helping*, or the two runs differ for a reason neither of us has found; round 72's number was then optimistic |
| **F3 5.5–6.49** | the load effect on this model is 2–3x anything the controls showed. Verdict unchanged but the margin is thin and the mechanism needs naming |
| **F4 at or above 6.49** | **the target is MET and round 72 is retracted.** Would mean tenancy alone accounted for a 33% shortfall, which no control here has ever shown |

**F4 is the one that would overturn the campaign's answer, so it gets named first and plainly.** I
do not expect it — but round 72's own prediction was 3.1x high and fell outside its band, so my
expectation is worth little here and the measurement is worth everything.

## Protocol

Identical to round 72's winning cell, nothing else changed: `numactl --cpunodebind=0,1
--membind=0,1 llama-bench -p 0 -n 128 -t 24 -r 5 -lm auto`. **Load read immediately before and
after, and reported with the number** — a low-load claim whose load was not read is the same
mistake in a new coat. If load has not fallen back near 32, the round waits rather than measures,
because measuring at load 77 again would answer nothing.
