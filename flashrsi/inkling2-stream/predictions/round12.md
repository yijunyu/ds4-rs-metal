# Round 12 - the whole expert FFN on Metal

Written 2026-12-10, before the kernel is compiled.
Round 11 fused the gate/up matvec. This round closes the per-expert unit: the gate/up matvec, the
**SITU pair activation** (`beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)`, betas 4 and 25) and the
**down matvec**, three dispatches, checked against the CPU oracle the forward uses
(`moe_sel_with`). One expert, one synthetic vector - the unit the MoE composes 8 times per layer.

## What was read before predicting

- Round 11: the gate/up matvec matches the CPU oracle at max |diff| 1.371e-6, cosine 1.000000000;
  the kernel is generic in `(rows, blocks_per_row, x)` and the down tensor is the same IQ2_XXS
  layout (rows = 4,608 = d, 9 blocks per row, input width 2,304).
- The forward's `moe_sel_with`: the fused gate/up tensor's first `d_expert_ff` rows are the gate,
  the next `d_expert_ff` the up; the SITU constants are `beta = 4`, `lb = 25`.
- The MSL `exp`/`tanh` are the fast intrinsics; the CPU oracle's `f32::exp`/`tanh` are accurate to
  a few ulp, so the SITU's contribution to the difference is ~1e-6, not a different formula.

## Prediction - flat, 0.000

**W1.** For layer 0 expert 0 and `x[i] = sin(0.017 i)`, the 4,608 down outputs match the CPU
oracle (dequantise both tensors, gu dot, SITU, down dot) with **max |diff| <= 1e-3** and
**cosine >= 0.999999**. The expected difference is ~1e-5 (FMA plus the fast transcendental); above
1e-2 or a cosine below 0.99999 is a wrong kernel.

**W2.** The two pipelines compile, the three dispatches complete in order, and the GPU time is
**reported, not witnessed**.

**W3.** The frozen reader still returns 0.000 with exit 0.

The direction stays **flat**. The value is the complete per-expert FFN on the GPU, which the router
and the served graph need next.

## Falsifiers

- **F1** max |diff| > 1e-2 or cosine < 0.99999;
- **F2** the MSL library or either pipeline fails, or the command buffer does not complete;
- **F3** either tensor is not IQ2_XXS, or the byte/row arithmetic disagrees;
- **F4** the reader exits non-zero or returns a non-zero rate.
