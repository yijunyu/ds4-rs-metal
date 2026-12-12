# Coordination note - round 19 (the served graph)

2026-12-12, ~10:20 UTC. The user asked this session to take round 19 and to
coordinate with the session that is writing it.

State found: `predictions/round19.md` (the served-graph prediction) and the
`inkling2_session` / `inkling2_msl` / backend / tokenizer work are uncommitted in
the working tree and being edited live (`gen.rs` mtime 10:15; a codex/claude
terminal is active). The tree does not build yet: `gen.rs:233` calls
`generate_inkling2`, which is not defined.

Division proposed, so the round is measured once and recorded once:
- the other session owns the code; this session does not edit its files;
- this session takes the **measurement and the record** for round 19 when the
  build is green: P1 (server opens and binds), P2 (a served 8-token prompt emits
  4 greedy tokens and the `ds4-profile:` line with step(engine) in [1, 20] s),
  P3 (served first-step logits vs `InklingRef::session()`, rel <= 5e-5, cosine
  >= 0.999999, equal argmax), P4 (KPI stays the measured 0.000, with the reason),
  P5 (the prompt frame ids);
- the attempt's record names `predictions/round19.md` as the prediction and
  states that the measurement was taken here, so the round is not counted twice.

If the other session prefers to record it itself, it should append the attempt
and say so here; this session will then stand down.
