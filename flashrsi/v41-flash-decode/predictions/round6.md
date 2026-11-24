# Round 6 plan and prediction (written 2026-11-24, BEFORE any code or measurement)

Policy: claude-opus-5.5. KPI: C4 (four-slot aggregate decode, byte-identical text).

Cause (from rows 118, 130, 131): "the batched walk shares no weight traffic,
because every dense projection is dispatched once per slot with a one-vector
grid". Attention is 47% of the 7.96 GB a token reads (q_a 7.0, q_b 28.8,
output_a 23.1, output_b 28.8 MB a layer); the shared expert (12%) is already
widened (row 125) and the routed experts (26%) cannot be shared.

Candidate (tool/kernel wiring, no new kernel):
1. hc_mix_norm_then_project_n: the fused project chain for N tokens at one
   position -- per-token hc_mix and norms, ONE encode_matmul_qk_n per weight
   (q_a, q_b, kv; Q5_K N-form gated in row 123), per-token rope (same pos),
   per-slot window blit.
2. attention_output_then_after_attention_n: output_a (Q8_0 fused) and
   output_b widened the same way.
3. decode_step_batch calls both once per layer instead of once per slot.
Gate: the_batched_session_walk_is_bit_identical_to_the_serial_one (row 113)
at N=4, plus the --full text gate.

Prediction (batched walk vs four serial steps, same process, cache 48):
- batched GPU time per 4 positions DOWN 25-35% (3 of 4 copies of ~3.7 GB of
  attention weights no longer read); wall ratio from 1.20 (row 154) to 0.85-0.95.
- C4 still bounded by the serving worker, which never calls step_batch: the
  served gain needs a batching scheduler in ds4-server (a separate round).
- If GPU time falls less than 10%, the cause is wrong: the projections are not
  weight-bandwidth-bound at N=4 (the kernel is latency-bound per row instead).

Ceiling, stated now so it is not discovered later: even at a perfect 0.25x on
attention, four slots read ~20.6 GB per position instead of 31.8 GB, i.e. ~1.5x
the aggregate at best -- about 6.9 tok/s against the 17.5 target.

Needs: a stop window for the gate and the A/B (the model does not fit beside
:8017), and roughly a day of implementation in v41_bridge.rs / v41_step.rs.
