# v41-prefill round 33 -- prediction (written before measuring, 2026-12-06)

A re-run of round 32's question, because round 32 never measured it. The metric,
the magnitude and the band are UNCHANGED -- a prediction that was never tested is
not owed a revision, and widening it now would be fitting the band to the trouble
I had collecting it.

## What was wrong, and what is different in the binary

Round 32's report was gated on `n % 128 == 0` alone. It printed zero times, and
zero was unreadable: it means "never ran" and "ran fewer than 128 times" equally.
I took it for the first, diagnosed the served route as reaching a different
funnel, and wrote two code changes on that. Both retracted -- the binary did hold
the format string and `gen.rs:234` does route to `generate_ds41`, which calls
`session.prefill`.

Three changes, each closing one way this round could lie:

1. **Both step funnels are counted**, `decode_step` and `decode_step_batch`, and
   the report NAMES the one that fired. No bet on which route runs.
2. **It reports at calls 1, 8 and 64** before every 128th. Absence of evidence
   can no longer read as evidence of absence.
3. **The format strings are verified present in the built binary** before the
   run, by `strings`, rather than inferred from a successful build.

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: GPU-busy as a fraction of per-step (or per-call) wall during prefill.
  magnitude **0.20**, band 0.10-0.40. Unchanged from round 32.
- the addendum's numeric falsifier also stands unchanged: `cbs/step` near **86**
  (2 submissions x 43 layers) confirms the per-layer host round-trip that the
  source comment describes -- expert ids are host-side, so the MoE tail cannot be
  encoded until the router's rows are readable. Near 1 refutes it.
- `tok/call` settles the v6 premise, which I wrongly called established:
  **1.0** means a served prefill really is 1019 sequential single-token steps;
  above 1.0 means it is not, and the v6 contract's premise was read off a route
  that is not the served one.
- falsifiers:
  - **GPU-busy above 0.70**: the engine is GPU-bound, the lever is kernel
    efficiency rather than scheduling, and the v6 stop clause fires -- this
    framing wrong a third time (storage, I/O-path, scheduling) means stop
    reframing and hand over what is measured.
  - GPU-busy below 0.05 for 43 layers of matmuls a step: suspect the
    accumulation, do not celebrate it.
  - **zero report lines again**: then the fault is not a threshold and not a
    funnel, and the next move is to stop instrumenting this engine from the
    inside and read it from outside the process instead.
  - KPI outside the family's +-2.2% of 260.9: the KPI is void as a drift anchor,
    as in rounds 29, 30 and 32. The instrument's own cost is now a live
    suspicion rather than a dismissed one, because round 32's accumulation ran
    on every step unprinted and its 13% regression could not be separated from
    the +19% device reads that round also had.
- not claimed: that this round settles whether prefill is I/O-bound. That
  question is now CONTESTED in both directions -- round 31's within-run accounting
  says I/O is ~18% of wall, round 32's between-run correlation says device reads
  and time move together -- and it needs its own design: two runs of the same
  binary differing only in page-cache warmth. This round is about the other 82%,
  whatever its true size turns out to be.
