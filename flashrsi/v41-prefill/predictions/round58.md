# v41-prefill round 58 -- prediction (written before measuring)

**Re-measure the floor under an acquired lease.** Rounds 48 and 50 spent ten ~1-hour
runs on ultrahub with **no lease** (round 56), so 246.7 was recorded provisional. The
lease is now held: slot 0 until 2026-12-07T10:11:47Z, granted after the tool probed
the host.

The campaign's own `CONTENTION-2026-12-06.md` says concurrent measurement on this box
understated device rates and may have made a 266.0 reading pessimistic. **So this
round tests whether my own ten readings were understated the same way.**

## Prediction

- metric: mean KPI over 5 consecutive clean runs **under the lease**. magnitude
  **+247**, band 229-264 (round 50's own band).
- reasoning: all ten rows recorded `neighbours_at_start=0`, and the only neighbour seen
  this session -- the Coder IQ2_XXS server on port 8811, which is `v41-flash-decode`'s
  benchmark -- had exited before round 48 began. A lease is not a quiet box, but the
  absence of the one process that competes for this T7 is evidence the runs were
  already quiet. **I expect no movement, which also means I expect this round to buy
  certification rather than a number.**
- falsifiers, meanings fixed now:
  - **leased mean above 264**: my ten readings WERE understated, every figure this
    session rests on is low, the floor family's 260.9 becomes the better estimate, and
    **round 53's "261.0 is not a floor" needs withdrawing.** This is the outcome that
    costs me the most and is the reason the round is worth its five hours.
  - **leased mean below 229**: the lease changed nothing and something else moves this
    metric by more than the band -- then the band itself is wrong and round 48 must be
    redone before anything else.
  - **half-width above 0.12**: five leased runs are noisier than five unleased ones,
    which would mean the lease is not the variable that matters and the 7-8.5% band is
    a property of the workload, not the environment.
- not claimed: that a leased measurement is a *quiet* measurement. The lease reserves a
  slot in a pool; it does not stop an unrelated process. What it buys is that no other
  **campaign** will start a round on this box while it is held -- which is exactly what
  was missing, and exactly what `CONTENTION-2026-12-06.md` was written about.
