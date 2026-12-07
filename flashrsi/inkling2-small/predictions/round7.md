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

## Stage A result, and the prediction for stage B (written before stage B ran)

**Stage A refuted the contention explanation.** `ar1` alone, with 58 GB of free pages and
only another lane's `glm53_token` (31 GB) on the box, returned `Error: Compute error.` again
in 68 s. The new classification scored it `error`, not `fail`, and the new `stderr_tail`
carried what the old runner threw away:

```
decode() failed: Compute error.
ggml_metal_synchronize: error: command buffer 0 failed with status 5
error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)
```

So the engine dies on its **first** Metal command buffer, out of GPU memory, while the host
has 58 GB free. Contention is refuted as the cause of round 6's void run, exactly as the
falsifier written above said it would be.

**Probe P1 found the cause.** The same file, same binary, one prompt, `-c 2048`: it answered
`30492` correctly at 8.8 tok/s. Both Mini files declare
`inkling2_loop.context_length = 1048576`, and the runner never passed `-c`, so the engine's
default context -- not the 8.5 GB of weights -- is what does not fit. Artifact:
`runs/r7_p1_ctx2048.diag.txt`.

**Instrument consequence**: `--ctx N` now reaches `llama-cli` as `-c N` and is recorded in
the result file, and it REFUSES a context that is not larger than the token budget (exit 69)
-- a 4096-token budget inside a 2048-token context would truncate the thinking the budget
exists for, and the unterminated-block rule would then score a context shortfall as a budget
error. Proved: exit 69 for `--ctx 2048`, and `-c 8192` verified to reach the binary's argv.

### Stage B prediction

- primary: with `--ctx 8192`, **passes in [17, 20] and errors in [0, 2]**. A band, and wider
  on the low side than the pre-stage-A band of [18, 20], because this arm is now known to
  have never produced a scored answer on this host: the only evidence for it is one prompt.
- secondary: **no task returns an engine failure.** If any does, the context fix is partial
  and the next question is which allocation still does not fit, not how capable the model is.
- falsifier: **passes < 17** means the UD-IQ2_XXS quantisation is materially weaker than the
  AD-IQ2_M one at the same tasks, which would be a finding about the quantisation and must
  be reported as one, with the caveat below.
- **not comparable, stated before the numbers exist**: the other session's AD-IQ2_M arm
  scored 19/20 at the engine's DEFAULT context. This arm will run at 8192. Two runs at
  different context sizes are not the same measurement, and for a clean comparison the
  AD arm has to be re-run at 8192 as well. Until it is, a 19-vs-N comparison is not quoted,
  and the honest statement is per-arm.
- not claimed: any tok/s figure (another lane holds 31 GB), and nothing about Inkling-2-Small,
  which remains unmeasurable on this host.

## Stage B result -- 19 of 20, and what it is not

`runs/mini_cap_r7_udiq2xxs.json`, ctx 8192, 20 scored, **19 pass, 1 fail, 0 errors**, about
seven minutes, audited clean by `audit_capability_json.py`. Host at start: 81.6 GB free, no
other large model resident.

| | arith | logic | format | code | premise | recall |
|---|---|---|---|---|---|---|
| UD-IQ2_XXS @ ctx 8192 | 3/3 | 2/2 | 4/4 | 5/5 | 2/2 | 3/4 |

The single failure is `rc4`, spelling `accommodate` backwards: the model replied
`e t a r e d o m m o c c a`, which is the reversal of a misspelling with an extra `r e`.
The checker's pattern is the correct reversal, so this is a genuine wrong answer and not an
instrument artifact. `fp1`, the false-premise task that exhausted 1536 tokens earlier and
errored at 4096 in the other arm, **passed** here.

### Prediction check, claim by claim

- **Realised**: stage B passes in [17, 20] -> 19. No task returned an engine failure -> 0
  errors. The band discipline held again where a point forecast would not have: 19 was not
  the centre I would have named.
- **Refuted**: stage A's primary, that `ar1` would generate when run alone. It errored, which
  is what retired the contention explanation and sent the round to P1 -- the prediction being
  wrong is how the cause was found, and the falsifier for it had been written down first.
- **Also refuted, earlier in the round**: that UD-IQ2_XXS was the only Mini GGUF here, and
  with it the provenance "correction" round 6 committed. Retracted in full.

### What is NOT claimed

- **No comparison with the other arm.** The AD-IQ2_M arm scored 19 pass / 0 fail / 1 error at
  the engine's DEFAULT context; this arm scored 19 pass / 1 fail / 0 errors at ctx 8192. Two
  different contexts are two different measurements, and the two arms failed on different
  tasks for different reasons. Both reading 19 is a coincidence of the count, not a measured
  tie. A clean comparison needs the AD arm re-run at ctx 8192.
- **Nothing about the engine's default context in general.** Measured: this file would not
  start without an explicit `-c` in 21 of 21 attempts, across host states from 80 MB to 58 GB
  free; the AD file demonstrably did start without one. That is a per-file difference with no
  mechanism established here, and no claim is made about which allocation differs.
- **No tok/s.** Not from this window and not from these runs.
- **Nothing about Inkling-2-Small**, whose registered KPI remains unmeasurable on this host.
