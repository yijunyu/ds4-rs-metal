# inkling2-small round 8 -- prediction (written before measuring)

19:58 UTC, lease to 20:42:48Z. Two single runs now sit in the record, each reading 19 of 20,
and NOTHING is known about whether a capability count on this host repeats. `crsi` said so
itself when round 7 was filed: *verdict improved recorded with no se/t/n*. A score whose
repeat variance is unknown cannot carry the sentence the campaign exists to write.

Two runs, in this order, because the first underpins any reading of the second.

## 8a -- repeat the SAME arm, same ctx, same seed

- **Prediction: row-for-row identical to round 7.** 19 pass, 1 fail, 0 errors, `rc4` the
  failure. Basis: `--temp 0 -s 1`, same file, same binary, same `-c 8192`; the only loose
  variable is Metal reduction order, which the engine does not promise to fix.
- band if it is not identical: passes in **[18, 20]**.
- **falsifier**: any task flipping means a capability count here is NOT reproducible, and
  then every single-run number in this campaign -- both 19s -- must be quoted with a repeat
  or not quoted. That would be the most useful outcome of the round, and it is the reason to
  spend seven minutes on a run whose answer I expect to already know.

## 8b -- the OTHER arm at the SAME ctx, to make the comparison legal

The AD-IQ2_M arm scored 19 pass / 0 fail / 1 error at the engine's **default** context. Round
7 declared that two contexts are two measurements, so this re-runs it at **ctx 8192**.

- **Prediction: passes in [18, 20], errors in [0, 1].**
- **Specific prediction, the discriminating one: `fp1` PASSES.** At the default context it
  errored with `n_predict 4096 ran out mid-thought`. The UD arm passed `fp1` at ctx 8192 in
  12.6 s. If the thinking it needs fits in 8192 but not in whatever the default resolved to,
  then that error was a CONTEXT shortfall wearing the budget's name, and the runner's budget
  message has been misattributing it.
- **falsifier**: `fp1` errors again at ctx 8192. Then the 4096-token budget genuinely is the
  limit for that task on that model, the budget message was right, and the next step is to
  measure how many tokens it wants rather than to raise the number by guess.
- **second falsifier**: this arm drops below 18. Then the engine's default context was
  HELPING it, which would be a surprise worth its own round.

## Fixed in advance

- Output paths: `runs/mini_cap_r8a_udiq2xxs_repeat.json`, `runs/mini_cap_r8b_adiq2m_ctx8192.json`.
  One writer per file, enforced by the lock.
- 8b runs a model another session owns the first reading of. The file records the model, the
  ctx and this session as the runner, and the earlier default-ctx result is not overwritten or
  restated -- it stands as what it was.
- Still not claimed: any tok/s, and anything about Inkling-2-Small, whose registered KPI is
  not measurable on this host.
