# v41-prefill round 41 -- prediction (written before measuring)

Does `DS4_CHUNK_MADV_ASYNC=1` actually move the blocking read off the main thread?

## One thing this round, and it is the deterministic half

Round 40 found 87% of the main thread's prefill samples in `madvise`, called
directly from `encode_ffn_chain_k`, where `MADV_WILLNEED` blocks on macOS until the
pages are resident. The flag issues the same hint from a detached thread.

**This round asks only whether the blocking left the main thread.** It does *not*
ask whether throughput improved. Those are separate questions and this campaign has
paid for mixing them.

### Why the KPI cannot be the primary observable here

Round 39's run returned **173.3 tok/s**. The band I had recorded for this regime was
218.5-268.3. **173.3 is outside it**, so the environmental spread is wider than the
record claimed -- about 173-268, which is 54%. A lever worth 10% cannot be seen
against that in one pair, and a single uncounterbalanced pair would manufacture a
mechanism. The KPI A/B is round 42, run ABA so drift is visible.

## Prediction

- primary metric: share of main-thread samples under `madvise`, with the flag on.
  magnitude **0.05**, band 0.00-0.15, down from **0.87**. This is near-deterministic:
  the call moves to another thread, so the main thread cannot be sampled inside it.
- secondary: `4_ffn_moe`'s host microseconds in the kprof line should fall
  materially. Same instrument, same run, far tighter than tok/s.
- correctness: **byte-identical by construction**, not by hope. `madvise` advises
  residency and never alters data, so no output can change. If decode output *does*
  change, the cause is elsewhere and the change must be reverted regardless of its
  speed.
- falsifiers, meanings fixed now:
  - **madvise still above 0.50 of main-thread samples**: the flag is not reaching
    this site, which is the failure mode that cost rounds 32, 33, 35 and 36. Check
    the flag reads before anything else.
  - **madvise leaves the main thread but the stage's host time does not fall**: the
    read is on the critical path by necessity, not by scheduling -- the main thread
    will simply block later, in `fill_layer`, which the pool timer already measures
    at 0.25 s a layer and would then show near 7 s. **That outcome is as valuable as
    a win**: it would convert "a defect" into "a capacity wall", and the pool timer
    is already in place to catch it.
  - **a new hot symbol appears on the main thread**: the cost relocated rather than
    went away, and the sample names where.
- not claimed: a throughput win. Round 42 measures that, counterbalanced. Round 41
  establishes only that the mechanism moved, which is a precondition for the win and
  not evidence of it.
