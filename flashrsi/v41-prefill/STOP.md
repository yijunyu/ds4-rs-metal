# v41-prefill: the declared stop condition is MET as of round 20

`spec.json` declares

    "stop": "the KPI reaches its target, or the budget is spent, or two
             consecutive rounds record no realised prediction."
    "stop_consecutive_unrealised": 2

and the record now reads:

| round | verdict   | delta   | predicted direction | realised? |
|-------|-----------|---------|---------------------|-----------|
| 18    | improved  | +319    | up                  | yes       |
| 19    | partial   | "0"     | up                  | NO        |
| 20    | no-effect | -31.6   | up                  | NO        |

Two consecutive. Neither is `inconclusive`, so both count. **The rule has fired.**

## Why nothing stopped

`crsi go` printed READY. The installed binary cannot read the rule:

    strings ~/.local/bin/crsi | grep -c stop_consecutive_unrealised   -> 0

The field name is absent from the artifact, so it is never deserialized. The
code that reads it is in `convergence-wt/crates/crsi/src/main.rs` as part of 136
UNCOMMITTED insertions, and that code's own comment records the same defect one
layer down: it exists because "a campaign whose own rule had fired was told READY
(tilers-fable, rounds 135 and 136, 2026-12-02)". The guard is in the source and
not in the artifact doing the work.

So every campaign's `stop_consecutive_unrealised` is decoration on this machine,
not only this one's.

## Letter and intent diverge here, and the difference is my own recording

- **As recorded**: rounds 19 and 20 are two consecutive unrealised rounds. STOP.
- **As round 19 deserved**: its three arms produced NO reader reading, so it
  tested no prediction. `inconclusive` with a non-numeric delta is what it
  should carry, and `inconclusive` does not count toward the streak — leaving
  one unrealised round, not two.

That second reading is not hindsight invented to dodge the stop: it is written
into `predictions/round20.md` and committed in a736c98, before round 20
measured and before the stale binary was found. The lesson there came from
`crsi meta`: rounds 16, 17 and 19 all recorded a `0`/`+0` delta for rounds that
measured nothing, and "an absence of observation is not an observation of zero".

The record is NOT being amended to resolve this. Rewriting a recorded
observation after it becomes inconvenient is worth less than the stop it would
buy back.

## What is actually true about the campaign, either way

Round 20 killed the lever it opened, so "another round at the same cause" is not
available regardless of the arithmetic:

- the expert-cache budget is live and took effect (69 -> 156 slots/layer,
  89.7 GB, seeding 84.8 -> 185.9 s) and fresh prefill got WORSE, not better:
  284.5 -> 326.0 ms/token on matched request position.
- the capacity canary did not fire (peak RSS 118.5 GB of 137, swap flat), so
  that is a real negative rather than a void arm.
- the pre-registered corollary held: this lever could not have reached 409 even
  had it worked, because 147 ms/token needs more streaming cost than the whole
  301.3 ms measurement contains.

KPI 223.1 against target 409. The residue is a new contract, not another round.
