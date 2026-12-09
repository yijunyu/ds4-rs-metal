# Round 80 — counterbalance the thread-placement result against load drift

Round 79 ran its arms in sequence, N1 first and N4/N8 later, while the host's load rose from ~25 to
85. The bimodality *inside* N4 (3.39, **7.07**, 3.38) rules load drift out as the cause of the
**spread**, since a monotone confounder cannot put the fast run in the middle. It does **not** rule
it out as a cause of the N4/N8 **means**.

So: **N1, N8, N1, N8, N1, N8** — six invocations alternating in time, so any load drift acts on both
arms equally. This is the counterbalanced design the record already demands of itself
(`uncounterbalanced-ab-manufactures-a-mechanism`), and round 79 did not use it.

It answers two things at once: whether N4/N8's low means were placement or load, and whether the new
best configuration holds up as the host gets busier — which is the load-robustness question for the
figure now being quoted.

## Prediction

**N1 mean 7.8–8.1 and tight in every position; N8 mean 3.5–6.5 with a spread above 25%.**
Point estimates **8.0** and **4.8**. Confidence **0.65**.

| outcome | reading |
|---|---|
| **F1 N1 ≈ 8.0 tight throughout, N8 scattered** | both round-79 findings confirmed on a counterbalanced design: the N4/N8 means were placement, not load, and N1 is load-tolerant over the window sampled |
| **F2 N1 falls below 7.0 in later positions** | **N1 is load-sensitive** and 8.063 is a quiet-host figure only. The KPI's headline would need the same conditional it carried at 7.74 |
| **F3 N8 comes in TIGHT this time (spread < 10%)** | **the bimodality was not a placement lottery** and round 79's strongest evidence — the variance structure — collapses. Its means would survive; its mechanism would not |
| **F4 N8 ≈ N1** | the entire effect vanishes under counterbalancing, so rounds 78 and 79 were order artefacts and the thread-placement conclusion is withdrawn in all three files |

**F3 is the branch with teeth.** Round 79's variance argument is the only evidence in this campaign
I have called "a shape across four arms rather than a story from two points", and it was measured
without counterbalancing. If the spread does not reproduce, that sentence was overconfident and I
should say so plainly rather than hunt for a reason the new data is wrong.
