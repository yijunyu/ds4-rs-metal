# v41-prefill round 48 -- prediction (written before measuring)

**Measure the band. Until it exists, no lever in this campaign can be graded.**

## Why this blocks everything else

Three KPI observations on one binary and one flag set: **173.3, 268.3, 277.1**.
Rounds 29, 30 and 32 were voided against a +/-2.2% band that was wrong for this
regime; round 47's band was the min/max of n=2, which covers a third observation
with probability 1/3 -- **so that falsifier had a ~67% prior chance of firing for
statistical reasons, not physical ones.**

Two KPI comparisons have already been refused this session because of the spread,
and the campaign's whole KPI movement to date (**261.0 -> ~272, +11**) sits inside
it. **A campaign that cannot see an effect smaller than its own spread cannot grade
its own levers.**

## Design

Five consecutive runs, same binary, same cold-path flags, nothing changed between
them. **Concurrent load recorded on every row** -- a second lane's `ds4-server` has
been running on this box (another session, another model, port 8811), left alone
because unowned work on a shared box is never killed, and it is a live confound
rather than something to absorb into "the regime".

## Prediction

- primary metric: relative half-width, `(max - min) / (2 x mean)`, over 5 runs.
  magnitude **+0.06**, band 0.02-0.20.
- secondary, a point prediction so it can be graded: **no run below +200**. If
  173.3 was load-driven rather than intrinsic, it should not recur.
- falsifiers, meanings fixed now:
  - **half-width above 0.25**: the regime really is that noisy, and no lever worth
    less than ~50% can ever be graded here on a single pair. Every future lever then
    needs N runs an arm, which roughly quintuples the cost of a round -- **or the
    campaign must switch to a deterministic observable** (fill seconds, byte counts,
    sample shares), which is what actually produced this session's findings.
  - **half-width below 0.02**: suspiciously tight for a 156 GB streaming workload.
    Check the runs are not reusing cached state between them before believing it --
    a band measured on warm pages would understate the cold-path spread and would be
    the same error as round 46's clean arm.
  - **a run below +200 recurs**: 173.3 was not an outlier, the distribution is
    bimodal, and a mean is the wrong summary -- the band would have to be stated as
    two regimes, probably keyed on neighbour load.
- not claimed: that a tight band makes the target reachable. Rounds 43-45 put the
  cold-path ceiling near +300 against a target of +324, and a narrower band does not
  move a ceiling. **This round buys the ability to grade, not the grade.**
