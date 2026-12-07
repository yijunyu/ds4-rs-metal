# inkling2-small round 6 -- prediction (written before measuring)

Written while another lane holds the GPU at 93%, so no round-6 data exists.

## Why this round exists, and what it is NOT

Round 5 closed every llama.cpp configuration for Inkling-2-Small on this host by arithmetic.
So the campaign measures the Inkling-2 model that **does** run here, Inkling-2-Mini (8.1 GB),
on the capability axis.

**This does not answer the original question.** The original question was whether
Inkling-2-**Small** is as capable as the retired DeepSeek-V4.1-Flash. Mini is a different
model. What this round answers is the practical question behind it: **is the Inkling-2 that
can actually be run on this machine as capable as the one that was retired?** The record must
not let the second answer stand in for the first.

## What changed since the earlier Mini run

The earlier run scored 19 pass, 0 fail, 1 error at an n_predict of 1536, and the error was
`fp1`, a false-premise task that exhausted its thinking budget. The budget is now 4096,
justified by that measurement. Nothing else about the task set changed: it is the same fixed
20 tasks, sha256 `a3d7808f109ce936a8017f2b48ca4f98c35f89647f014292efa39df104cf73ab`, with all
20 checkers verified.

## Prediction

- primary: **20 of 20 pass, 0 errors.** The one error was a budget shortfall and the budget
  is now 2.7x larger.
- secondary: **0 wrong answers**, as in the earlier run. A thinking model that reaches an
  answer on this set got every one right.
- falsifiers, meanings fixed now:
  - **fp1 now FAILS rather than errors**: that is a real capability gap, found only by giving
    the model room to finish. It would be the most informative outcome of the round and must
    be reported as a finding, not as a regression.
  - **any task still errors at 4096**: the budget reasoning was wrong, and the right response
    is to measure how many tokens that task actually wants rather than to raise the number
    again by guess.
  - **fewer than 19 pass**: something other than the budget changed between the runs, and the
    round must find it before any score is quoted -- the runner was edited twice since.
- not claimed: the comparison. The DeepSeek-V4.1-Flash arm has not been run, so no "as
  capable as" statement is available from this round. One arm is one arm.

## Carried, unchanged

- Errors are scored `error`, never a silent pass or fail. That distinction is what turned
  the earlier 19/20 into a budget finding instead of a false capability claim.
- The checkers are deterministic; no model grades another model.

## Addendum, 19:20 UTC -- written before the run, when the chip became reachable

Two harness edits were needed first, and both were proven offline before any device time:

- **lease re-entry** (`flashrsi/v41-prefill/leased_run.sh`). `crsi device acquire` refuses on
  ANY chip usage and cannot tell the holder from a stranger, so this campaign could not
  re-enter the slot it already held until 20:42:48Z. The guard now reads
  `crsi device status`, re-enters only its OWN grant, and demands
  `LEASE_REENTRY_REASON` in writing. All four branches were made to fire: no reason -> 5,
  non-holder -> 2, not enough time left -> 3, holder with reason -> runs.
- **checkpointing** (`capability_run.py`). The summary is now written after EVERY task and
  `--resume` declines to re-run a task already scored. Proven with an offline stub binary:
  20/20 written, then a 7-row partial resumed without re-running those seven. What is
  scored did not change -- same set, same sha256, same checkers, same 4096 budget.

The re-entry reason recorded for this run: **the KPI of this round is a deterministic
pass/fail count at temp 0, not a rate.** A co-tenant changes how long the run takes, not
which answers the checkers accept. A tok/s reading taken in the same window would NOT be
admissible and none is claimed from it. The neighbour is another lane's `llama-server`
(PID 33065, Qwen3.6-35B, ~29 GB, 0% CPU); Mini needs 8.5 GB on a 128 GB host.

### Wall-time prediction, so the lease can be sized

- band: **12-45 minutes** for all 20 tasks, magnitude ~20 min. Basis: the earlier Mini run
  measured 13.6 tok/s generation and 32.9 tok/s prompt; thinking is typically 150-800
  tokens, so 11-60 s of generation per task, plus a model load per task that the page
  cache should serve after the first (8.5 GB on a box with ~99 GB free).
- `fp1` is the one task expected to be expensive: if it uses the whole 4096-token budget
  that is ~300 s on its own.
- falsifier: if the total exceeds the 82 minutes of lease left, the run is killed at the
  boundary and resumed in the next window from the checkpoint -- which is what the
  checkpointing was added for, and the partial file must be read as partial (`scored` < 20).

### Provenance correction made before the run

The extractor comment claimed the verified transcript came from "Inkling-2-Mini IQ2_M".
There is no IQ2_M Mini on this host; the only Mini GGUF is UD-IQ2_XXS, 8,486,237,632 bytes.
The comment now names the file that exists. This changes no measurement, but the earlier
19/20 figure is hereby attributed to UD-IQ2_XXS, not to a quant that was never present.

---

# Declared while the run is in flight, 19:25Z -- a contamination risk, before the result

Two capability-shaped runs are on this GPU at once:

- pid 18911, **mine**: `Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf`, prompt `Compute 847 * 36`.
- pid 17595, **not mine**: `Inkling-2-Mini-UD-IQ2_XXS-mainline.gguf`, prompt `A file is 19...`
  -- another lane running a different Mini variant on similar tasks. It took no lease.

This campaign holds the lease; the other run does not, and the lease cannot exclude it. That
is the structural finding recorded earlier, now biting in the other direction.

**Why it matters here, and it is not only about timing.** The runner puts a **900 s timeout**
on each engine call and scores a task that exceeds it with `generation timeout 900 s`.
Contention can therefore turn a task that would have PASSED into a timeout, and a timeout
read as a capability result would be wrong. So:

- **any task scored as a timeout in this run is void**, not a capability finding, and must be
  re-run alone before it is counted either way;
- a pass is still a pass -- contention does not make a deterministic checker accept a wrong
  answer;
- so this run can only UNDERSTATE the score, never overstate it. A 20/20 would stand; a
  19/20 with a timeout would not.

Also: the lease has **81 minutes** left and the runner's own comment notes that twenty tasks
at up to 900 s each can outlast a lease window. If the run outlives the lease, that is
recorded as what happened rather than quietly accepted, as in rounds 1 and 2.

## Outcome, 19:30 UTC -- the round is VOID as a capability reading

The UD-IQ2_XXS arm completed all twenty tasks and every single one came back
`Error: Compute error.` from the engine, at 0.0 tok/s. The runner scored all twenty as
`fail` and printed `0.0000 passed=0/20 errors=0`.

**That 0/20 is not a capability result and is not quoted as one.** The prediction of 20/20
is neither realised nor refuted: the generations did not happen. What the round actually
produced is two instrument defects and one open question:

1. **An engine failure was scored as a wrong answer.** `r.returncode` was never checked and
   the engine's error line passed the reply extractor as an answer. Fixed; the error text,
   a non-zero exit and a clean run were each proved against an offline stub.
2. **Two sessions wrote one output path.** Another session was running this same script from
   this same directory on a different Mini variant (Uncensored AD-IQ2_M) into the same
   `mini_cap_r6.json` and `.log`. No single flush mixed the arms, but this arm's finished
   twenty-row file was overwritten by the other arm's two-row snapshot about a minute after
   it was read, and the launcher log was truncated: the numbers above have no surviving
   artifact. A one-writer lock was added and proved.
3. **Open: why the compute errors.** Contention is a candidate, not a conclusion -- the same
   model and binary reached 19 of 20 earlier today, and the box was at ~75-95 MB free pages
   with three large models resident. The arm must be re-run ALONE before anything is said
   about it.

The other session's arm is passing (7 of 7 at the time of writing) and is still in flight,
so the device is left to it rather than contested further.
