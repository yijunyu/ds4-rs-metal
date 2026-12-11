# Round 3 - layer 1's short convolution, clips and V norm on the chained rows

Written 2026-12-11, before the code is compiled. Rounds 1-2 put layer 1's
attention input and its q/k/v/rel projections on Metal (mix 1.097e-5, norm
2.193e-5, q 2.098e-5, k 1.621e-5, v 2.670e-5, rel 4.673e-5). This round closes
the mechanisms between the projections and the attention block: the causal
4-tap convolution on K and V, the Q/R scale-then-clip, and the per-head RMS
norm on the convolved V - all on **the GPU's own rows**, checked against the
reference's own formulas on the same rows.

## What was read before predicting

`crates/ds4_metal/src/bin/inkling2_probe.rs` `metal_attn_run` (layer 0): the
static conv kernel `conv_taps` at 1e-6 against the FMA oracle on the convolved
V (|v|max ~3.9), `scale_clip_rows` at 1e-5, `vnorm_heads` at 5e-6 (the 1e-6
band was refuted on convolved V in round 24). The reference's `convolve` adds
the input, sums the taps, and scales by `1/sqrt(k+1)` for the static branch; K
is clipped per KV head before the block, R per head over 16 values. The layer-1
weights (`blk.1.attn_k_conv`, `attn_v_conv`, `attn_q_clip`, `attn_rel_clip`)
are the reference's per-layer f32 tensors.

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the static 4-tap conv on the GPU's K rows, against the reference's
  formula with FMA on the same rows: max |diff| <= 1e-6.
- **W2** the same on the GPU's V rows: max |diff| <= 1e-6.
- **W3** the Q scale-then-clip on the GPU's q rows (48 heads x 128, per-channel
  `blk.1.attn_q_clip`, row L2 cap `qk_clip_threshold`): max |diff| <= 1e-5.
- **W4** the R scale-then-clip on the GPU's rel rows (48 heads x 16,
  `blk.1.attn_rel_clip`): max |diff| <= 1e-5.
- **W5** the per-head RMS norm on the GPU's convolved V (8 heads x 128, eps
  1e-6): max |diff| <= 5e-6.
- **W6** the round-1/2 witnesses (mix, norm, q/k/v/rel) still print and hold.
- **W7** the frozen reader prints 0.000 and exits 0.
- Instrument: `--metal-mix --proj --attn --layer 1 --tokens 100,...,800`.

These are isolated kernel witnesses: the oracle consumes the GPU's rows, so
the bands are the layer-0 mechanism bands, not the chained-input bands. The
chain error is carried separately by W6's projections.

## Falsifiers

- **F1** any W1-W5 band miss -> the kernel misreads a real layer-1 tensor or
  the chained row.
- **F2** a layer-1 weight is missing or the wrong shape -> the model reading is
  wrong.
- **F3** layer 1 is not sliding -> the shape reading is wrong.
- **F4** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not the relative-position scores, the sink softmax or the attention tail; not
the residual, the ffn mix or the MoE; not the 48-layer forward; not the served
path.
