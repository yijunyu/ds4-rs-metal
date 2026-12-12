# Round 13 - the whole global layer on the Metal chain

Written 2026-12-12, before the code is compiled. Rounds 10-12 closed the
global input front end on layer 5 (mix rel 6.403e-7, three norms 1.907e-6,
projections 9.5e-6-2.0e-5, dynamic taps and convolutions inside 1e-4). What has
never run is the rest of a global layer: the tau scaling of Q and R, the
full-causal scores (no sliding window), the sink/value block, the tail, the
residual rule at `il % 6 != 0`, the ffn mix over the real stack, the routed MoE
and the close against the graph's own `forward_upto(6)`.

This round extends `--metal-mix` to a global layer instead of duplicating the
chain: the three input norms and the per-projection input row, the dynamic K/V
convolution, and a new tau kernel. Everything after the attention block (the
residual rule, the ffn mix, the MoE, the post-conv and the close) is the path
layers 1 and 6 already use.

## What was read before predicting

`crates/ds4_metal/src/inkling2_forward.rs` `forward_upto`: on a global layer
`mix` produces three rows (q, k, v) from the learned `attn_res_query`, each row
is normed with its own `attn_*_inp_norm`, `attn_q` reads the q row, `attn_k` the
k row, `attn_v` the v row and `attn_rel` the q row; K and V are convolved with
the static kernel plus the projected taps; after the clips Q and R are
multiplied by `tau = 1 + alpha*log(max(1, (pos+1)/floor))`; the block runs with
`swa = false` (all keys). Layer 5 is not a block boundary (5 % 6 != 0), so the
layer adds `inp_sa` and the ffn mix reads the single pushed snapshot plus the
residual stream.

`log_scaling_alpha = 0.1`, `log_scaling_n_floor = 128000`; for a prompt of 8
tokens `(pos+1)/floor < 1`, so `tau` is exactly 1.0 on this fixture and cannot
witness the kernel. The kernel is therefore witnessed on synthetic positions
where the formula is not the identity, and the chain asserts the fixture's tau
is 1.0 rather than pretending the multiply was exercised.

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the nq=3 mix over layer 5's real stack (the pushed layer-0 snapshot
  then the residual stream): relative max <= 5e-5 (round 10's re-registration),
  cosine >= 0.999999.
- **W2** the three input norms on the GPU's own rows, each against
  `rms_norm_w` with its own tensor: max |diff| <= 1e-5, cosine >= 0.999999.
- **W3** q/k/v/rel on the GPU's own normed rows (q and rel from row 0, k from
  row 1, v from row 2): max |diff| <= 1e-3, cosine >= 0.999999.
- **W4** the taps (`attn_k_conv_proj`/`attn_v_conv_proj` x the normed k/v
  rows) at max |diff| <= 1e-3, cosine >= 0.999999; the dynamic convolution on
  the GPU's rows and GPU taps against `convolve(..., Some(taps))` at
  max |diff| <= 1e-4 (round 12's band).
- **W5** the Q/R clip on the GPU's rows: max |diff| <= 1e-5, and the fixture's
  tau is exactly 1.0 (asserted, then multiplied through).
- **W6** the tau kernel on synthetic positions 1,280,000.. (tau ~1.23):
  max |diff| <= 1e-6 against the reference formula.
- **W7** the full-causal scores (`swa = false`, extent from the shape) against
  the reference block's scores at max |diff| <= 1e-4, cosine >= 0.999999; the
  sink softmax and value sum at max |diff| <= 1e-4, cosine >= 0.999999.
- **W8** the tail (gate <= 2e-5, output projection <= 2e-5 with cosine, post
  conv <= 1e-5, whole tail <= 1e-4 with cosine) on the GPU's attention rows.
- **W9** the ffn mix <= 2e-5, ffn norm <= 1e-5, MoE ids unchanged at t0, ffn
  post-conv <= 1e-5, the second residual bit-exact.
- **W10** the whole layer 5 against `forward_upto(6)`: relative max <= 5e-5
  (round 9's gate), cosine >= 0.999999.
- **W11** the frozen reader prints 0.000 and exits 0; the dispatch times are
  printed.
- Instrument: `--metal-mix --proj --attn --layer 5 --tokens 100,...,800`.

## Falsifiers

- **F1** a projection differs -> a global row was fed to the wrong norm or the
  wrong projection input (the failure mode the sliding path cannot show).
- **F2** taps or dynamic conv over band -> the tap order, the scale
  `1/sqrt(2k+1)` or the layer-5 tensors are misread.
- **F3** the synthetic tau differs -> the kernel's position indexing is wrong.
- **F4** the scores differ with the mechanisms inside their bands -> the
  full-causal key range or the extended rel bias is misread.
- **F5** the whole layer outside 5e-5 relative with W1-W9 realised -> the
  residual rule or the ffn stack at layer 5 is composed wrongly.
- **F6** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not layers 11/47 or the global block boundary, not the output head, not the
stateful session, not the served path.
