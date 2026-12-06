# v41-prefill round 24 -- prediction (written before measuring, 2026-12-06)

## Why there is a round 24 at all

Round 23's gate did not fire. `DS4_V41_COST=1` produced no `ds4-cost-pread`
line, because `print_cost` sits in `v41_step.rs` on the V4.1 decode-step path and
the served chunked-prefill path this benchmark uses never reaches it. The
counter exists and is unreachable from here, so whether `pread_span` is taken on
this model is still unknown and the madvise line stays untouched.

Making the counter reachable IS the work. This round is an INSTRUMENT round: it
changes no read path and must not move the KPI.

## Two edits, both instrument-only

1. `macos.rs`: after the line that already reports seeding, print
   `PREAD_TAKEN` / `PREAD_DECLINED`. Seeding copies tens of GB through exactly
   the `ensure` path under test, so by that point the counters are either large
   or the premise is wrong. They are `pub(crate)` and `macos.rs` is in the same
   crate.
2. `macos.rs`: the seeding line says "by router bias" and that is FALSE whenever
   the `.expertpop` sidecar exists -- `ensure`'s caller prefers measured
   popularity and falls back to the bias only without a profile. Every run in
   this campaign loaded the sidecar ("expert popularity profile loaded from
   ...expertpop (43 layers)"), so every run seeded by MEASURED popularity while
   the log said bias. It misled my own records: rounds 19-22 all describe the
   seeding as bias-ranked. Say which prior was actually used.

## Prediction

- magnitude **+0.95** -- the taken fraction, `taken / (taken + declined)`.
- the counters are both printed and non-zero-sum, i.e. seeding did go through
  `pread_span`.
- the KPI, if read, stays inside 2% of the 40 GB mean of 257.3. Round 23 gave
  the harness's real repeatability -- 254.7 and 259.9 on identical
  configurations five hours apart, 2.0% -- and an instrument-only edit that
  moved the KPI past that would mean it is not instrument-only.
- falsifiers, in order of what each would mean:
  - no line prints again: the edit is in the wrong place, or seeding is skipped
    on this path. Do not guess a third location; find the call graph first.
  - `declined` dominates: `pread_span` is declining, the `copy_nonoverlapping`
    fallback over mmap is the real path, the madvise is doing necessary work and
    **the double-read hypothesis is dead.** The named successors take over: all
    32 threads pread on one shared fd, and the destination is an `MTLBuffer`'s
    `contents()` rather than heap memory.
  - both counters are zero: seeding does not reach `ensure` at all, and the
    whole read-path analysis of rounds 22-23 is built on the wrong function.
  - the KPI moves more than 2%: the edit is not instrument-only; revert it and
    find out what it touched.
- method refinement, from what crsi did with round 23: that round recorded a KPI
  by-product of +5.2 while its predicted +350 belonged to a stage-2 edit that
  never happened, and crsi scored it as `magnitude_miss predicted +350, observed
  +5.2`. That signal is noise. **When a round's action is gated and the gate
  fails, the KPI by-product is not the prediction's delta** -- record the delta
  as not credited and keep the by-product in the detail. This extends the rule
  taken after rounds 16, 17 and 19.
