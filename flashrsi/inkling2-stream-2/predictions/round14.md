# Round 14 - the global branch on a second layer, and the stack at depth 11

Written 2026-12-12, before the probe is run. Round 13 closed layer 5 (the
first global layer) with every mechanism inside its band and the whole layer at
2.721e-7 relative. Its stated residue included a question this round answers:
was that a general global branch, or a branch calibrated to layer 5? Layer 11
is the second global layer (`11 % 6 = 5`, not a block boundary), it sits two
block pushes deep (`blocks` after layers 0..10 holds the snapshots taken at
layers 0 and 6), and its tensors are a different set of the same storage types.

## What was read before predicting

The GGUF tensor table (a read, not a measurement) says layer 11 stores
`attn_q/k/v/rel/gate/output` as **Q8_0** and the experts as **IQ2_XXS gate/up
+ IQ3_XXS down**, the same storage types as layer 5 and different from layer
1's Q6_K tail. The same table says the last global layer, 47, stores its
experts as **IQ2_S + IQ4_XS**, and the output head is `output_norm.weight`
(F32) + `output.weight` (Q6_K, 201024 rows) with a final
`output_res_query.weight` - the next round's subject, not this one.

`inkling2_forward.rs` `forward_upto`: the block rule pushes `inp_sa` when
`il % block_size == 0` and adds it otherwise, so at `il = 11` the mix has
`blocks.len() + 1 = 3` states; the ffn mix runs over the same three. Layer 11
is not a boundary, so the layer adds `inp_sa` and the ffn reads the residual
stream after the add. The tau, the full-causal scores and the tail are the
code paths round 13 already exercised.

`inkling2_probe.rs` `metal_mix_run`: the global branch is selected by
`s.is_global(il)`, the norm names are read per layer, the projections read
rows 0/1/2/0, the dynamic conv branch is chosen by `global`, and the tail
dispatches Q6_K or Q8_0 from the stored type. The chip has no per-layer
constant: layer 11 should run with **no code change**. If it needs one, the
generality claim is refuted before any number.

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the nq=3 mix over **three** states (pushed layer-0 and layer-6
  snapshots plus the residual stream): relative max <= 5e-5 (round 10's
  re-registration), cosine >= 0.999999. The absolute is expected to grow with
  depth and is printed, not gated.
- **W2** the three input norms on the GPU's own rows: max |diff| <= 1e-5,
  cosine >= 0.999999.
- **W3** q/k/v/rel on the GPU's own normed rows (q, rel row 0; k row 1; v row
  2), all Q8_0: max |diff| <= 1e-3, cosine >= 0.999999.
- **W4** taps (`attn_k_conv_proj`/`attn_v_conv_proj` x the normed k/v rows) at
  max |diff| <= 1e-3 and cosine; the dynamic convolution at max |diff| <= 1e-4
  (round 12's band).
- **W5** the Q/R clip on the GPU's rows: max |diff| <= 1e-5; the fixture's tau
  is exactly 1.0 (asserted), the synthetic-position tau kernel is exact
  (<= 1e-6).
- **W6** the full-causal scores against the reference block's scores at
  max |diff| <= 1e-4, cosine >= 0.999999; the sink softmax and value sum at
  max |diff| <= 1e-4, cosine >= 0.999999. Depth 11 raises the residual and the
  score magnitudes; the band is pre-registered at the same 1e-4, not widened
  in advance.
- **W7** the tail on the GPU's attention rows: gate <= 2e-5, output projection
  <= 2e-5 with cosine, post-conv <= 1e-5, whole tail <= 1e-4 with cosine. The
  storage type is read and dispatched; the census predicts Q8_0.
- **W8** the ffn mix over **three** states <= 2e-5, ffn norm <= 1e-5, MoE ids
  unchanged at t0, MoE output against the reference's own MoE at the same
  rows, ffn post-conv <= 1e-5, the second residual bit-exact.
- **W9** the whole layer 11 against `forward_upto(12)`: relative max <= 5e-5
  (round 9's gate), cosine >= 0.999999; the absolute is predicted to exceed
  layer 5's 6.104e-5 and is printed with |ref|max.
- **W10** the frozen reader prints 0.000 and exits 0; the dispatch times are
  printed.
- **W11** no code change and no new kernel: the same `--metal-mix --proj
  --attn` chain, invoked with `--layer 11`, produces W1-W10. A source edit
  needed to make layer 11 run falsifies the generality claim.

Instrument: `--metal-mix --proj --attn --layer 11 --tokens
100,200,300,400,500,600,700,800`.

## Falsifiers

- **F1** a norm or projection differs -> a per-layer name or row rule is
  wrong at depth, and round 13's layer-5 match was a coincidence of that
  layer's tensors.
- **F2** the 3-state mix exceeds 5e-5 relative while its weights and its
  apply-given-reference-weights are inside their bands -> the extra state's
  f32 summation order, not a wrong state; the band is then re-registered with
  the component witnesses, as round 21 did at 9 states.
- **F3** the scores or the block differ with the mechanisms inside their
  bands -> the full-causal key range or the extended rel bias does not carry
  to depth 11.
- **F4** the tail refuses the stored type or differs -> the Q6_K/Q8_0
  dispatch is still layer-1-specific.
- **F5** the whole layer outside 5e-5 relative with W1-W8 realised -> the
  block-stack composition at depth (the push at layer 6, or the residual rule
  at 11) is wrong.
- **F6** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not layer 47, not the output head, not the stateful session, not the served
path, not the boundary at layer 12.
