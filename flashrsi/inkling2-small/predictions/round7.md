# inkling2-small round 7 -- prediction (written before measuring)

19:40 UTC. Round 6's UD-IQ2_XXS arm returned `Error: Compute error.` for all twenty tasks
and is void. The other session's AD-IQ2_M arm finished 19 passed / 1 error / 20 scored and
audits clean, so the *engine* plainly worked for that process in that window. This round
re-runs **this** arm **alone** to find out whether the compute errors were the box or the
arm.

## The question, stated so it can come out either way

Round 6 left contention as a **candidate** cause, not a conclusion. The competing
explanations:

- **(a) the box**: three large models and ~80-95 MB of free pages at the time. Then a solo
  run generates normally.
- **(b) this binary/model pair or the GPU's state**: then a solo run errors the same way,
  and contention was never the cause. This is the explanation I would otherwise have
  assumed away, which is why the probe comes before the twenty-task run.

The same file and the same binary reached 19 of 20 earlier today, which is evidence for
(a) but not proof: that artifact did not survive, so its host state was never written
down. That is exactly the gap the new `host_at_start` field closes from this round on.

## Staged, so a wrong guess costs one task and not a window

- **Stage A**: `--only ar1`, solo. Decides (a) vs (b) for ~1-6 minutes of device time.
- **Stage B**: the full twenty, only if stage A generated.

## Prediction

- **Stage A primary**: ar1 **generates** -- scored `pass` or `fail`, not `error`. Basis:
  this model and binary answered it correctly earlier today, the box now has ~98 GB of free
  pages against ~80-95 MB during the void run, and the only co-tenants are another lane's
  `glm53_token` (11.6 GB) and an idle `llama-server` (0.7 GB resident).
- **Stage A secondary**: the reply is `30492` (847*36), as it was earlier today.
- **Stage B**: passes in **[18, 20]**, errors in **[0, 2]** -- a band, not a point, because
  every per-run point forecast in the retired campaign failed and every band held. Centre
  19/20 with 0 errors: the earlier error was `fp1` exhausting 1536 tokens and the budget is
  4096, but `fp1` is a false-premise task whose pass depends on a checker matching a refusal,
  so I do not claim it as a certainty.
- **Falsifiers, meanings fixed now**:
  - **ar1 errors solo**: contention is REFUTED as the cause. The next step is then to
    discriminate binary vs model file vs GPU state, NOT to re-run twenty tasks.
  - **passes < 18**: something changed between two runs of the same file with the same
    binary, and that must be found before any score is quoted.
  - **a task errors at 4096 tokens**: the budget reasoning carried from round 6 was wrong,
    and the response is to measure what that task wants, not to raise the number again.
- **Not claimed**: any tok/s figure. Another lane's `glm53_token` holds 11.6 GB on the box,
  so a rate taken now is not admissible; the capability count is, because the checkers are
  deterministic at temp 0.
- **Not claimed**: that this answers the campaign's registered KPI. Mini is not Small, and
  Small remains unmeasurable on this host.

## Carried

- Distinct output path per arm (`runs/mini_cap_r7_udiq2xxs.json`), and the one-writer lock
  now refuses a second writer anyway.
- Engine failure scores `error`, never `fail` -- the fix round 6 paid for.
- `host_at_start` is recorded in the result file, so a later round can compare the state a
  reading was taken in instead of guessing about it.
- `--only` is selection only: `n_tasks` stays 20 and `scored` says how many ran, so a probe
  cannot be read as a result.
