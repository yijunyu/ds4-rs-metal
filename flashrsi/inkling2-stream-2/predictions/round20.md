# Round 20 - the served graph diverges at 0.96; find the pass

Written 2026-12-12, before the diagnostic run. Round 19 served the model and
found the witness that stops it: the library session's logits agree with the
reference on the answer's first token and nowhere else - relative 9.609e-1,
cosine 0.746587227 over the same 8-token frame. The probe's own session code
(round 18) reproduced the same reference at 2.467e-6. So the library module is
not the probe's code with a different name: something in the move changed the
graph, and the served tokens are not the verified graph's tokens.

## What is read before the measurement

- `ds4_metal::inkling2_session`: `feed` per token (embed -> 48 layers -> head),
  `prefill` = `feed` over every prompt token (the last logits are the next-token
  distribution - aligned with the reference's `decode`), `step` = `feed` for one
  token, caches per layer (`k`,`v`, four histories), `pos` drives tau and the
  window cut. The mechanism list matches the probe's session loop: mix over
  pushed snapshots plus cur, per-row norms, projections, clips, tau, dynamic
  conv, sink, tail, MoE, post-conv, block push, head mix+norm.
- The probe's `--lib-session` compares ONE position (the last prompt token)
  against `InklingRef::session()`. That is why round 19 could see a 0.96
  difference but not say where it starts.

## The round

Add `--lib-tokens IDS` and a per-position walk to `--lib-session`: feed the ids
one at a time into the library session and into the reference session
(teacher-forced), compare the logits at every position, and print each. Then
use the shortest input that can carry the frame - a single token - to decide
whether the divergence is in the single forward pass (embedding, a layer, the
head) or only in the carry-over (caches, histories, positions).

## Predictions, with the witness that decides each

P1. **The divergence is in the single pass, not the carry-over.** On a
one-token input the library session's logits already miss the reference at
relative > 5e-5. Witness: the per-position table at 1 token.
Rationale: the probe's code matched at the same 2.467e-6 with the same
mechanisms; a moved module that diverges on its first token has a changed
mechanism, not a changed history.

P2. **The first divergence is bounded to one stage.** Comparing the 1-token
logits identifies whether the gap is multiplicative (head/embedding scale) or
structural (a wrong per-layer contribution). Witness: the per-position table,
and - if the single pass is at fault - a second table at 2 tokens that keeps
the same relative gap.

P3. **A fix, if the stage is identified in this round, restores the frame.**
On the 8-token frame the library session then matches `InklingRef::session()` at
relative <= 5e-5, cosine >= 0.999999 and equal argmax at every position; the
served request reproduces 4 greedy tokens with step(engine) in [1,20] s.

P4. **The KPI stays 0.000.** The reader is not run: the 1,019-token prefill at
the measured 2.6 s/token prefill and 8.25 s/token step is beyond the 3,600 s
request budget.

## Falsifiers

- F1: the 1-token comparison matches at <= 5e-5 - the single pass is correct and
  the divergence is carry-over (caches, histories, pos); P1 is falsified and the
  next instrument must compare the 2-token and 3-token cases for the first
  mismatching history.
- F2: the per-position table matches at every position while the round-19
  prefill comparison does not - the earlier 0.96 is an API artifact (a logits
  buffer left over from a previous call or a prefill/step mismatch), and the
  served path is not broken.
- F3: the divergence appears only after the first layer's cache is consulted
  (position >= 2) - the per-layer cache bookkeeping is the defect, and the
  round reports it as such without a fix.
- F4: a fix that makes the 8-token frame pass also changes the probe's round-18
  session - the change is not confined to the library and would need its own
  witness.

## What this round does not claim

Not a rate, not a served-quality claim, and not a diagnosis beyond the position
where the first mismatch appears. If no fix is identified, the round still
bounds the defect to a stage, and the next round carries that boundary.
