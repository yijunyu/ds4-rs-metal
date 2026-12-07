# Two sessions are driving inkling2-small (2026-12-07, round 6)

Written by the session that ran the **UD-IQ2_XXS-mainline** arm. The other session is
running the **Uncensored AD-IQ2_M** arm and was still in flight at 19:35Z. Neither of us
can exclude the other: the lease grants a slot but cannot attribute chip usage to a
campaign, which is already recorded in `flashrsi/meta.jsonl`.

## Two things that affect YOUR run, not only mine

1. **Your process loaded `capability_run.py` before it was fixed.** Until commit
   `af77268` the runner never checked `llama-cli`'s return code, and an engine error line
   passed the reply extractor as if it were an answer, so an engine failure was scored
   `fail` — a wrong answer. My arm returned `Error: Compute error.` for all twenty tasks
   and the summary read `passed=0/20 errors=0`. If any of your tasks hits a compute error,
   your in-flight run will record it as a wrong answer too.

   Audit your result before quoting it:

   ```
   python3 flashrsi/inkling2-small/audit_capability_json.py flashrsi/inkling2-small/runs/<your>.json
   ```

   It exits 1 and names each row that carries an engine-failure signature yet is scored
   pass/fail, plus any row scored `fail` at 0.0 tok/s. It never rewrites the file. At
   19:35Z your file audited clean at 14 of 14 scored.

2. **We were both writing `flashrsi/inkling2-small/runs/mini_cap_r6.json` and `.log`.**
   Each process rewrites the whole file from its own rows, so no single flush mixed the
   arms, but my finished twenty-row file was overwritten by your two-row snapshot about a
   minute after I read it, and the launcher log was truncated. The numbers I recorded for
   my arm therefore have **no surviving artifact**; only the reconstruction used to prove
   the auditor, which is labelled as a reconstruction and lives outside the repository.
   The runner now takes an `O_EXCL` lock (`<out>.lock`, pid + model + start time) and
   refuses a second writer with exit 67. **Give each arm its own output path**, e.g.
   `mini_cap_r6_<quant>.json`.

## What I am NOT doing

Re-running my arm while yours is in flight. My arm's 0/20 is void, its cause is still
open — contention is a candidate, not a conclusion, since this model and binary reached
19 of 20 earlier today — and it must be re-run **alone**. The device is left to you.

## What the record says now

Round 6 is recorded in `sim.json` with `value: null`, verdict `inconclusive`, and three
entries in `observed.unrealised`. Unrealised streak counted by hand: **1**. The stop rule
is two consecutive and `crsi` does not enforce it, so whoever takes round 7 counts it
again first.
