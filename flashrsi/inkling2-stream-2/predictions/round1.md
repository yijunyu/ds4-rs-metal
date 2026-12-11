# Round 1 - the first cross-layer mechanism on Metal: layer 1's attention-input mix

Written 2026-12-11, before the code is compiled. This is the first round of the
fresh `inkling2-stream-2` source contract (same frozen KPI, benchmark and
harness as `inkling2-stream`, whose rounds 16-24 recorded nine consecutive
unrealised predictions and met its stop rule; its 24-attempt ledger is left
untouched).

## What was read before predicting

`crates/ds4_metal/src/inkling2_forward.rs` (the reference): every inverted
attention input comes from `mix` over the block stack - per token, `states` is
the pushed snapshots in order followed by the current residual stream, each
state RMS-normalised with eps 1e-6 (no weight), scored by the learned
`attn_res_query` with scale `1/sqrt(4608)`, softmaxed, and summed. Layer 1 is a
sliding layer (`attn_res_block_size = 6`, so `il % 6 != 0`), its query set is
one row (`nq = 1`), and the mixed row then takes `blk.1.attn_norm` before the
q/k/v projections.

`crates/ds4_metal/src/bin/inkling2_probe.rs`: layer 0's whole layer is on Metal
and checked against `forward_upto(1)` (W9); the two-state mix is exercised for
the *ffn* input (W8's comment records that round 22's one-state oracle agreed
with the kernel on the wrong row). What is not exercised is the **attn-res**
mix: the mix that builds layer 1's attention input from the real block stack
with `blk.1.attn_res_query`, followed by `blk.1.attn_norm`. That row is the
first thing a 48-layer Metal forward needs that the probe does not check.

## Prediction

The KPI is flat at 0.000: this round adds no served path, so the frozen reader
still reports the load refusal ("the served path has no decode graph yet").

- **W1** layer 1's attn-res mix over the real states from
  `forward_upto(tokens, 1)` - the layer-0 snapshot then the layer-0 output,
  which is the reference's `states = blocks + cur` order - `nq = 1`, scale
  `1/sqrt(4608)`, eps 1e-6, matches `InklingRef::mix_states` on the same
  states: max |diff| <= 2e-5 and cosine >= 0.999999.
- **W2** the RMS norm kernel applied to the GPU's mixed rows, against
  `rms_norm_w` on the reference's mixed rows with `blk.1.attn_norm`:
  max |diff| <= 4e-5 and cosine >= 0.999999.
- **W3** the frozen reader prints 0.000 and exits 0; its stderr still names
  "the served path has no decode graph".
- Instrument: `--metal-mix --layer 1 --tokens 100,200,300,400,500,600,700,800`
  on the five-shard set; 8 tokens x 2 states x 1 query x 4608.

## Falsifiers

- **F1** W1 max |diff| > 2e-5 or cosine < 0.999999 -> the mix kernel misreads
  the real state set, the learned query, the scale or the eps.
- **F2** W2 max |diff| > 4e-5 or cosine < 0.999999 -> the norm chain or the
  layer-1 `attn_norm` tensor is misread.
- **F3** the probe refuses layer 1 (not sliding, query length != 4608) -> this
  round's reading of the model shape is wrong.
- **F4** the reader exits non-zero or prints anything but 0.000 -> serving
  changed classification, which this round did not intend.

## What this round is not

Not a whole layer-1 Metal pass, not a 48-layer forward, not the served path.
