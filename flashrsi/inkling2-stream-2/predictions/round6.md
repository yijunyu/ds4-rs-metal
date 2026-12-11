# Round 6 - layer 1's pre-MoE path on the GPU chain

Written 2026-12-11, before the code is compiled. Rounds 1-4 carried layer 1's
attention half onto Metal (tail chain 3.815e-6); round 5 ran the routed MoE on
layer 1's real ffn row, but built that row with the reference's helpers. This
round closes the gap: the residual add, the ffn mix over the real block stack
and the ffn norm, all on the GPU chain, ending at the layer-1 ffn input.

## What was read before predicting

`crates/ds4_metal/src/inkling2_forward.rs`: after the attention tail,
`cur = inp_sa + tail` (layer 1 does not push a snapshot, `1 % 6 != 0`); then
`mix(blocks, cur, ffn_res_query, nq = 1)` - states = the pushed snapshots then
`cur`, each RMS-normalised at 1e-6, one learned query, softmax, sum - then
`rms_norm_w` with `ffn_norm`. For layer 1 the block stack from
`forward_upto(tokens,1)` is one snapshot (layer 0's `inp_sa`), so the ffn mix
reads two states. The kernels: `residual_add` (bit-exact), `mix_weights`/
`mix_apply` (registered at <= 2e-5 on two real states, round 1), and
`rms_norm_w_rows` (<= 1e-5).

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the residual add (`cur` + the GPU's tail) is bit-exact (0.0e0).
- **W2** the ffn mix over the real two-state stack (`blk.1.ffn_res_query`,
  nq=1) matches `mix_states` on the same states: max |diff| <= 2e-5,
  cosine >= 0.999999.
- **W3** the ffn norm kernel on the GPU's mixed row (`blk.1.ffn_norm`,
  eps 1e-6) matches `rms_norm_w` on the same row: max |diff| <= 1e-5.
- **W4** the frozen reader prints 0.000 and exits 0.
- Instrument: `--metal-mix --proj --attn --layer 1 --tokens 100,...,800`.

The witness chain this round is GPU residual -> GPU mix -> GPU norm; the oracle
consumes the GPU's own rows, so these are mechanism bands. The ffn post-conv
and the residual after the MoE are not in this round (the MoE output on the
GPU chain is round 7's subject), and the whole-layer comparison against
`forward_upto(2)` follows the MoE composition.

## Falsifiers

- **F1** any W1-W3 band miss -> the mix/norm kernel or the layer-1 tensors are
  misread on the real chain.
- **F2** `ffn_res_query`/`ffn_norm` is missing or not 4,608 values.
- **F3** layer 1's block stack is not one snapshot -> the shape reading is
  wrong.
- **F4** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not the MoE on the GPU ffn input, not the ffn post-conv, not the second
residual, not the whole layer, not the 48-layer forward, not the served path.
