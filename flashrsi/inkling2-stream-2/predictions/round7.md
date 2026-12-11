# Round 7 - the whole layer 1 on Metal

Written 2026-12-11, before the code is compiled. Rounds 1-6 put every mechanism
of layer 1 on Metal: the attention input mix, the q/k/v/rel projections, the
K/V conv, the clips, the V norm, the scores, the sink block, the tail, the
residual add, the one-query ffn mix and the ffn norm (ffn norm 4.768e-7). The
routed MoE on the layer's real ffn row is round 5 (router 9.537e-7, MoE
3.457e-6), but it was measured through `--metal-moe`, not inside the chain.
This round closes the chain: the routed MoE on the **GPU-built** ffn row, the
4-tap ffn post-conv, the second residual, and the whole-layer witness against
`forward_upto(2)`.

## What was read before predicting

`crates/ds4_metal/src/inkling2_forward.rs`: after the ffn norm, the routed MoE
(sigmoid router, top-8 by `prob + exp_probs_b`, weights renormalised and scaled
by `expert_weights_scale`, SITU on the fused gate/up, down), then a causal
4-tap convolution of the MoE output (`ffn_post_conv`, scale 1/sqrt(5)), then
`cur = inp_sa + conv`. The layer-0 whole-layer witness registers 5e-5/cosine
0.999999 against `forward_upto(1)`; the layer-1 mechanisms are individually at
4e-7-5e-6, so a whole-layer number near 1e-5 is expected.

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the ffn post-conv kernel on the GPU's MoE rows (`blk.1.ffn_post_conv`,
  4,608 channels, 4 taps) against `convolve` on the same rows:
  max |diff| <= 1e-5.
- **W2** the second residual (layer input + GPU post-conv) is bit-exact.
- **W3** the whole layer-1 output (GPU chain from the layer input through the
  GPU MoE) against `forward_upto(2)`'s cur: max |diff| <= 5e-5,
  cosine >= 0.999999 - the layer-0 whole-layer band.
- **W4** the frozen reader prints 0.000 and exits 0.
- Instrument: `--metal-mix --proj --attn --layer 1 --tokens 100,...,800`.

The MoE is the round-5 kernel code inline: router logits on the CPU (the
reference's arithmetic, GPU-verified at 1e-5 in round 5), the top-8 selection,
and the experts on the GPU with the layer-1 types (gate/up IQ2_XXS, down
IQ3_XXS).

## Falsifiers

- **F1** the ffn post-conv band missed -> the convolution misreads the layer-1
  tensor or the MoE rows.
- **F2** the whole-layer band missed (max > 5e-5 or cosine < 0.999999) -> one
  of the chained pieces compounds beyond the registered bands.
- **F3** the expert/router types are outside the kernel's support.
- **F4** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not layer 2, not the block stack beyond layer 0's snapshot, not the 48-layer
forward, not the served path.
