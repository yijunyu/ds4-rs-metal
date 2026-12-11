# Round 5 - the routed MoE on layer 1's own ffn input

Written 2026-12-11, before the code is compiled. Rounds 1-4 carried layer 1's
attention half onto Metal, ending at the tail (tail chain 3.815e-6, cosine
1.0). The next link is the ffn: the reference's `mix` with the **one** learned
`ffn_res_query` over the block stack, `ffn_norm`, the routed MoE, the 4-tap
post-conv and the residual. This round puts the routed MoE on the layer-1 ffn
input, on the real row.

## What was read before predicting

`crates/ds4_metal/src/inkling2_forward.rs`: the ffn mix is
`mix(blocks, cur, ffn_res_query, nq = 1)` (one query, not the attention's
three), each state RMS-normalised at 1e-6, softmaxed; then `ffn_norm`. For
layer 1 the block rule does not push (`1 % 6 != 0`), so the states are the
layer-0 snapshot plus the layer-1 residual stream.

`metal_moe_run` (layer parameterised): router `blk.N.ffn_gate_inp` (F32 or
IQ2_XXS) dot + sigmoid, top-8 by `prob + exp_probs_b`, weights renormalised and
scaled by 8, the fused gate/up (IQ2_XXS on layers 0-39) with SITU, the down
(IQ2_XXS or IQ3_XXS on layers 0-39), router at <= 1e-5 and the weighted MoE at
<= 1e-3/cosine 0.999999. It currently feeds `sin(0.017 i)`, not a real row.

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the router logits on layer 1's real ffn row (first of the 8 tokens)
  against the CPU dot: max |diff| <= 1e-5.
- **W2** the GPU-logit top-8 selection equals the CPU-logit selection (ids and
  order), including the `exp_probs_b` bias.
- **W3** the weighted 8-expert MoE output (SITU, gate/up IQ2_XXS, down
  IQ3_XXS) against the CPU oracle on the same row: max |diff| <= 1e-3,
  cosine >= 0.999999.
- **W4** the frozen reader prints 0.000 and exits 0.
- Instrument: `--metal-moe --layer 1 --tokens 100,...,800`.

The ffn input is derived through the reference's own public helpers
(`forward_upto(tokens,1)`, `mix_states`, `rms_norm_w`), so this round does not
reuse the GPU chain for the input; it isolates the MoE on a real row and a new
layer's expert types. The ffn mix/norm/post-conv/residual GPU witnesses are the
next round.

## Falsifiers

- **F1** the router type is neither F32 nor IQ2_XXS, or the gate/up/down types
  are outside the kernel's support -> the census is wrong.
- **F2** the router band or the MoE band is missed -> the kernel misreads the
  real row or the layer-1 experts.
- **F3** the selection differs between CPU and GPU logits -> the top-k/bias
  rule is misread.
- **F4** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not the ffn mix/norm on Metal, not the ffn post-conv or the residual, not the
whole layer, not the 48-layer forward, not the served path.
