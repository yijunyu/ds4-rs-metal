# Charter state, 2026-12-24

Every campaign in this repository is closed, stopped, or blocked. No round can
be taken, and `crsi go` says so for all nine.

| campaign | charter | why no round |
|---|---|---|
| v41-prefill | closed 2026-12-07 | operator retired DeepSeek-V4.1-Flash; closed at round 67. Last KPI 259.9 of 261 |
| v41-cache | closed 2026-12-09 | same retirement; round 4 had already closed the lever by measurement |
| v41-mem | closed 2026-12-07 | same retirement. Last KPI 0 of 2 |
| v41-flash-decode | closed 2026-12-07 | same retirement. C4 6.946 of 17.5 |
| inkling2-small | closed 2026-12-09 | operator decision on the corrected record |
| inkling2-stream | **stopped 2026-12-11**, flag set today | contract's stop rule fired on rounds 16-24; its residue successor was opened the same day citing that |
| inkling2-stream-2 | stopped 2026-12-20 | user instruction; round 68 unmeasured. Best 0.963 of 6.49 |
| v41-flash-decode-fable | **no charter entry** | a `crsi transfer` continuation; carries STOP.md and its own sim.json |
| inkling2-small-fable | **no charter entry** | a `crsi transfer` continuation; carries NOTE.md and its own sim.json |

Only the `inkling2-stream` row changed today, and it changed a flag to match a
stop the repository had already recorded in its successor's own charter text.
No claim is made by that edit and no review was taken, because it asserts
nothing beyond the existing record.

## Why `crsi go` still reports nine blocked campaigns

Not a charter problem. Six of the seven charter entries already carry
`active: false` with a `closed` or `stopped` date, and `go` reports them
anyway, because **`active: false` does not gate `go`** — the same defect
recorded the same day in `META-REVIEW-2026-12-24.md` against idle-latency's
`idle_ready` signal, where it affected one campaign. It affects seven here.

The two `-fable` continuations have no charter entry at all, so there is no
flag to set for them: `crsi transfer` creates a campaign `go` will report
without ever writing it into `loops.json`.

**Neither can be fixed from a round.** `go` needs to honour `active: false`,
crsi needs a `close` subcommand, and `transfer` should write its continuation
into the charter. All three are changes to crsi, which is the operator's,
between campaigns.

## What is NOT claimed here

That any of these campaigns reached its target. None did. v41-prefill got
closest, 259.9 against 261, and was closed by a retirement rather than by
meeting it.
