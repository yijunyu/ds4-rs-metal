# Round 8 - the block-boundary layer (layer 6)

Written 2026-12-11, before the code is compiled. Round 7 closed layer 1 whole
on the Metal chain (2.098e-5, cosine 1.0). Layer 1 is a **non-boundary** layer:
its block rule is the residual add before the ffn. Every sixth layer (`6, 12,
...`) **pushes** `inp_sa` instead of adding it, and its ffn input is the
attention tail itself. This round generalises the chain to the boundary rule
and runs layer 6.

## What was read before predicting

`crates/ds4_metal/src/inkling2_forward.rs`: at a boundary layer
(`il % attn_res_block_size == 0`) the reference pushes `inp_sa` into the block
stack, does **not** add it to `cur`, sets `ffn_inp = cur` (the attention tail),
mixes over the pushed stack plus `cur`, and finishes `cur = ffn_inp + conv`.
Layer 6 is a block boundary (`6 % 6 == 0`) and a sliding layer
(`is_global = pattern[6]`, the global pattern being 5, 11, ..., 47), so the
attention chain is the one rounds 1-7 verified at layers 0/1; the new element
is the push rule and layer 6's tensors (the dense types may differ per layer,
and the run's type ensures will say).

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** layer 6's whole output against `forward_upto(7)`'s cur: max |diff| <= 5e-5,
  cosine >= 0.999999 (the layer-0/1 whole-layer band).
- **W2** the boundary rule is applied: the ffn input is the attention tail
  itself (no residual add) and the ffn mix reads `blocks + 2` states - the
  pushed layer input and the tail - which the whole-layer number can only pass
  if both are right.
- **W3** layer 6's mechanism witnesses (attn-input mix, q/k/v/rel projections,
  K/V conv, clips, V norm, scores, block, tail, ffn mix/norm, MoE, post-conv)
  print and hold their registered bands.
- **W4** the frozen reader prints 0.000 and exits 0.
- Instrument: `--metal-mix --proj --attn --layer 6 --tokens 100,...,800`.

## Falsifiers

- **F1** the whole-layer band missed -> the push/residual rule or a layer-6
  mechanism is misread.
- **F2** a layer-6 tensor is outside the kernels' type support -> the dense
  types vary by layer and the chain needs an extension.
- **F3** layer 6 is global rather than sliding -> the chain's q/k/v split is
  not written.
- **F4** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not the global layers (5, 11, ..., 47), not a second non-boundary layer, not
the 48-layer loop, not the served path.
