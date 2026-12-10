# Round 13 - the MoE unit on Metal

Written 2026-12-10, before the kernel is compiled.
Round 12 closed the single-expert FFN. This round composes the layer's routed MoE on the GPU: the
**router matvec**, the sigmoid, the `exp_probs_b` **top-8 selection**, the renormalised weights, the
8 selected experts' FFNs (the round-12 kernels), and the weighted sum - checked against the
forward's `moe_sel_with` oracle for one token. One layer, one synthetic vector; the selection and
the 8 scalar weights are computed on the CPU from the router logits, so the comparison isolates the
GPU arithmetic.

## What was read before predicting

- The forward's `moe_sel_with` (read in full): `probs = sigmoid(router x)`, the selection key is
  `probs[e] + bias[e]` descending with the ascending id on ties, the weights are
  `probs[e] * expert_weights_scale / (sum of selected probs + 1e-20)`, and each expert is the
  round-12 gu -> SITU -> down FFN.
- The shape: 384 experts, 8 used, `expert_weights_scale = 8`, SITU betas 4 and 25.
- Round 12: the per-expert FFN matches at 1.907e-6; the down is IQ3_XXS, the gate/up IQ2_XXS.
- The arch's `expert_router_f32` is true, so the router is expected F32 and gets a plain F32 dot
  kernel; if the tensor is not F32 the same quantised matvec covers it with `rows = n_expert`.

## Prediction - flat, 0.000

**W1.** The router's 384 logits from the Metal F32 dot match the CPU oracle's within **1e-5**
(expected ~1e-6; FMA only).

**W2.** For the CPU-selected 8 ids, the GPU's 8 expert FFNs and the CPU's weights produce the MoE
output (4,608 values) matching the oracle within **1e-3** and **cosine >= 0.999999** (expected
~3e-6: eight 1.9e-6 experts under weights that sum to 8).

**W3.** The frozen reader still returns 0.000 with exit 0.

**Observation, not a witness:** the ids selected from the GPU's own logits are reported against the
CPU's. A flip would name the selection's sensitivity, not falsify the arithmetic.

The direction stays **flat**. The value is the routed MoE - router, selection, eight experts, the
weighted sum - which the served layer composes with attention next.

## Falsifiers

- **F1** the router logit diff > 1e-4;
- **F2** the MoE max |diff| > 1e-2 or cosine < 0.99999;
- **F3** the router is neither F32 nor IQ2_XXS, the gate/up is not IQ2_XXS, or the down is neither
  IQ2_XXS nor IQ3_XXS;
- **F4** the reader exits non-zero or returns a non-zero rate.
