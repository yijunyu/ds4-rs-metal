# Round 4 - layer 1's attention block and tail on the chained rows

Written 2026-12-11, before the code is compiled. Rounds 1-3 put layer 1's
attention input, q/k/v/rel projections, K/V convolution, Q/R clips and V norm
on Metal (mix 1.097e-5, norm 2.193e-5, proj 1.6e-5-4.7e-5, conv 0.000e0, clips
1.4e-6-2.9e-6, vnorm 9.5e-7). This round closes the attention half: the
relative-position scores, the sink softmax and the value sum (the block), then
the gate/output/post-conv tail.

## What was read before predicting

`crates/ds4_metal/src/bin/inkling2_probe.rs` `metal_attn_run` (layer 0): the
scores kernel `attn_scores` at <= 1e-4/cosine 0.999999, the sink value sum
`attn_sink_sum` at <= 2e-5 on reference scores and <= 1e-4 on its own, the tail
gate at <= 2e-5 (Q6_K matvec + sigmoid), the output projection at <= 2e-5, the
post-conv at <= 1e-5, and the whole tail against `attention_tail` at <= 1e-4.
The reference's `attention_block(il, q,k,v,r,in_q,scores)` and
`attention_tail(il, attn, in_q)` are layer-parameterised and are the oracle the
earlier whole-layer rounds checked against the graph. The per-layer tensors:
`attn_rel_bias.weight` (f32, extent x 16), `attn_sink_proj.weight` (f32),
`attn_gate.weight` and `attn_output.weight` (Q6_K), `attn_post_conv.weight`
(f32, 4 x 4608).

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the scores kernel on the GPU's own chained q/k/v/rel rows and the
  layer-1 bias table, `swa = sliding_window_pattern[1]`: max |diff| <= 1e-4,
  cosine >= 0.999999 against the reference block's returned scores.
- **W2** the sink softmax and value sum on the GPU's scores and the GPU's
  normed V, against the reference block's attention output on the same rows:
  max |diff| <= 1e-4, cosine >= 0.999999.
- **W3** the tail gate (Q6_K `attn_gate` on the reference's attention input +
  sigmoid, multiplied into the GPU's attention rows): max |diff| <= 2e-5.
- **W4** the output projection (Q6_K `attn_output`, 4,608 rows x 6,144):
  max |diff| <= 2e-5, cosine >= 0.999999.
- **W5** the post-convolution (4,608 channels, 4 taps) on the GPU's projection
  output, against the reference's `convolve`: max |diff| <= 1e-5.
- **W6** the whole tail against `attention_tail(1, GPU attn rows, reference
  input)`: max |diff| <= 1e-4, cosine >= 0.999999.
- **W7** the frozen reader prints 0.000 and exits 0.
- Instrument: `--metal-mix --proj --attn --layer 1 --tokens 100,...,800`.

The K clip is a CPU step (no K-clip kernel exists; the layer-0 probe does the
same), and the sink projection stays the reference's. The band for W2/W6 is the
layer-0 chain band, not the isolated-kernel band, because the GPU's rows are
chained.

## Falsifiers

- **F1** any W1-W6 band miss -> the block or tail kernel misreads a real
  layer-1 tensor or the chained row.
- **F2** a tail tensor is not Q6_K or the wrong shape -> the model reading is
  wrong.
- **F3** layer 1 is not sliding, or the window/threadgroup bound is exceeded.
- **F4** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not the residual add, the ffn mix, the ffn norm, the MoE or the ffn post-conv;
not the whole layer; not the 48-layer forward; not the served path.
