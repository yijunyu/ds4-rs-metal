# Round 6c prediction (written 2026-11-24, BEFORE measurement)

Policy: claude-opus-5.5. Instruments: tests/v41_session_step_batch_is_bit_identical.rs
(identity gate) and tests/v41_batch_interleaved_cost.rs (serial vs batched walk,
arms interleaved in one process, arm-level median ratio), Coder IQ2_XXS export,
DS4_V41_EXPERT_CACHE=48, :8017/:8011 stopped (user-approved 2026-11-24).

Candidate (wiring): DS4_V41_BATCH_PROJECT=1 -- decode_step_batch runs every
slot's engram, HC mix+norm and attention project in ONE submission per layer
(hc_mix_norm_then_project_batch), with q_a/q_b/kv streamed once through the
grid-y N-form (gated synthetic: 0.60x GPU of four single rows, row 200).

Cause: the batched walk re-runs the project chain per slot: N submissions and
N weight passes per layer.

Prediction:
- Identity gate: bit-identical at N=4 and N=1 (all logits equal).
- Batched command buffers per position DOWN by 120 (40 layers x 3 slots).
- Batched/serial wall ratio DOWN by 0.04-0.10 from the flag-off ratio measured
  in the same session (project ~15 ms GPU of ~80 ms a token, x0.60 on 3 of 4
  copies, plus 120 fewer commits).
- If the ratio moves less than 0.02, the project is not where the batched walk
  loses; if the gate fails, the pre-pass reorders something the per-slot path
  depended on.
