# Round 15 - the last global layer, the last expert type, and the bands at depth

Written 2026-12-12, before the code is compiled. Round 14 closed layer 11,
the second global layer, at 5.712e-7 relative and found the one band that does
not transfer: the ffn post-conv's absolute 1e-5, refuted at depth by Metal's
contracted multiply-add (1.526e-5 against a contracted 0.0, relative 5.3e-8).
This round goes to the end of the stack: layer 47, the eighth and last global
layer, which sits nine states deep (the snapshots pushed at 0, 6, ..., 42 plus
the residual stream) and whose experts are the last type class the chain has
never run - **IQ2_S gate/up + IQ4_XS down** (the census read from the GGUF
tensor table; layers 0-39 are IQ2_XXS/IQ3_XXS, layer 40+ mixes IQ2_S with
IQ4_XS).

## What was read before predicting

`inkling2_probe.rs` already carries both kernels and their tables from the
old contract's rounds 14/15 (`expert_matvec_iq2s` with `iq2s_grid`,
`expert_matvec_iq4xs` with `iq4nl_values`, both verified there at 1.073e-6 and
1.848e-6 on layer 40). The chain's MoE section still refuses them: its two
`ensure!`s accept only IQ2_XXS gate/up and IQ2_XXS/IQ3_XXS down, and its
gate/up dispatch always binds the IQ2_XXS grid and signs. The fix is a type
dispatch, not a kernel.

The depth bands are the second subject. The absolute stage bands were
registered on layers 1 and 5; the measurements that exist now say their
residue is a magnitude effect, not a kernel effect: over six layers the Q clip
grew 9.537e-7 -> 5.722e-6 and the tail chain 1.431e-5 -> 3.433e-5 while every
relative stayed near 1e-7. At layer 47 those two absolute bands would be
refuted by the layer's own magnitude. The bands that depend on magnitude are
therefore re-registered in the form that transfers - relative to the stage's
own maximum, with the absolute still printed - exactly as the mix gate
(round 10) and the post-conv (round 14) were. Three gates change: the Q/R
clip, the ffn mix and the tail chain. The norm gates stay absolute because an
RMS normalisation is scale-invariant; the score, block and projection bands
stay absolute because the clips bound q/k and the V norm bounds the value
rows, so those residues did not grow from layer 5 to 11.

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the nq=3 mix over **nine** states: relative max <= 5e-5 (round 10),
  cosine >= 0.999999; the absolute is printed.
- **W2** the three input norms on the GPU's own rows: max |diff| <= 1e-5,
  cosine >= 0.999999.
- **W3** q/k/v/rel on the GPU's own rows (all Q8_0): max |diff| <= 1e-3,
  cosine >= 0.999999.
- **W4** taps <= 1e-3; the dynamic convolution <= 1e-4, cosine >= 0.999999.
- **W5** the Q/R clip: relative max <= 5e-5 of |clip|max (re-registered from
  the 1e-5 absolute, which the measured 6x growth over six layers makes
  non-transferable); the absolute stays printed; tau is exactly 1.0 on the
  fixture and the synthetic-position tau is exact (<= 1e-6).
- **W6** the full-causal scores <= 1e-4 and the sink/value block <= 1e-4,
  cosines >= 0.999999.
- **W7** the tail: gate <= 2e-5, output projection <= 2e-5 with cosine, the
  4-tap post-conv <= 1e-5, and the whole tail chain relative <= 5e-5 of
  |tail|max (re-registered; absolute printed), cosine >= 0.999999.
- **W8** the ffn mix over nine states: relative <= 5e-5 of |mix|max
  (re-registered from 2e-5 absolute; absolute printed), cosine >= 0.999999;
  ffn norm <= 1e-5; the MoE's t0 ids unchanged; the ffn post-conv contracted
  <= 1e-6 and relative <= 5e-5 (round 14's form); the second residual
  bit-exact.
- **W9** the whole layer 47 against `forward_upto(48)`: relative max <= 5e-5,
  cosine >= 0.999999; absolute printed with |ref|max.
- **W10** the frozen reader prints 0.000 and exits 0; the dispatch times are
  printed.
- **W11** the IQ2_S/IQ4_XS MoE is the same selection and the same output as
  the reference's `moe_sel` on the layer's own ffn rows at t0 (ids equal; the
  output max printed).

Instrument: `--metal-mix --proj --attn --layer 47 --tokens
100,200,300,400,500,600,700,800`.

## Falsifiers

- **F1** the IQ2_S gate/up differs -> the grid table or the buffer layout is
  bound as IQ2_XXS's, and the type dispatch is wrong.
- **F2** the IQ4_XS down differs -> the values table or the block-per-row
  count is wrong for the 32-value block.
- **F3** a stage outside its band while the stage's own absolute is small ->
  the relative re-registration is hiding a real error, and the absolute is the
  witness.
- **F4** the whole layer outside 5e-5 relative with W1-W8 realised -> the
  nine-state stack or the residual rule at 47 is composed wrongly.
- **F5** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not the output head, not the stateful session, not the served path, not the
full 48-layer chain on our own state.
