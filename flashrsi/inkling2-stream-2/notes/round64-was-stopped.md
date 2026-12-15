# Round 64 was stopped mid-run, on the operator's instruction

2026-12-15, 12:24-12:25Z.

## What was stopped and why

Two drivers were running this campaign. The opencode-driven one committed
`8f7ad7b` (round 64 - restore the tier's capacity check) and `cf2b987` (its own
round 63 record) and took a fresh ultrahub lease to 15:41:54Z; this session
committed `2f002aa` for the same round 63 four minutes later. The crsi device
lease keys on the CAMPAIGN name, so it granted both. The operator was asked
whether to keep two drivers and answered: stop the opencode side.

Round 64 had run 41 minutes and had finished only its warm-up token. Its
partial log is kept beside this note as `round64-stopped-partial.log`; its
prediction is committed at `8f7ad7b`. Nothing in it was conclusive yet: the
witness its F1 names is the `N of 80.0 GB pinned` clause and after one token the
tier was only `3.8 of 80.0 GB`, so the capacity check it set out to verify had
not yet been exercised. **Round 64 is unmeasured, not refuted.** Whoever takes
it next should re-run it unchanged; the prediction stands as written.

## How it was stopped, and why in that order

`crates/ds4_server` has no signal handling at all - no SIGTERM handler, no
`ctrlc` or `signal_hook` dependency - so a SIGTERM to `ds4-server` terminates it
wherever it happens to be, including inside a command buffer. This repository's
own record is that killing Metal work mid-flight wedges the GPU until a reboot.
So:

1. the partial log, reader output and prediction json were copied out first;
2. the reader (`kpi_decode_tps.py`) and its launcher shell were SIGTERMed, so
   the server would receive no further requests;
3. the server was left to finish the request already in flight - drain before
   SIGTERM, never during;
4. only then was `ds4-server` stopped, and the ultrahub slot released.

## What now holds the campaign to one writer

`flashrsi/loops.json` now carries a `claimant` block for inkling2-stream-2
(`b3bfe44`), in the same shape the inkling2-small entry has used since
2026-12-08.

**It is not sufficient on its own, and that is worth writing down:** `crsi go`
does not print the claimant. A driver that follows `crsi go` alone will not see
the claim, which is why the opencode service itself was stopped rather than
merely asked. If a second driver is ever wanted again, the lease is not the
mechanism - it cannot tell two writers of one campaign apart - and neither is
the claim, unless `crsi go` is taught to surface it.
