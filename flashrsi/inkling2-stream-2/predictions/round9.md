# Round 9 - the whole-layer gate as a relative quantity

Written 2026-12-11, before the relative gate is run. Round 8 measured layer 6's
whole output at **1.526e-4 absolute, cosine 1.000000000**, while every layer-6
mechanism was at 2.4e-7-1.1e-5; the routed experts' gain turns a ~1.1e-5 ffn
input difference into ~1.5e-4 in the layer output, and the residual stream's
magnitude grows with depth. The absolute band borrowed from layers 0/1 is
dimensionally wrong past depth; this round re-registers the whole-layer gate as
the **relative** max (`max|gpu-ref| / max|ref|`) and keeps the absolute printed.

This is a band re-registration with a written basis, the same kind round 24
recorded for the V norm (1e-6 refuted on convolved V, re-registered at 5e-6).
The band is written before the relative measurement; round 8's absolute number
is the basis, not a result of this round.

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** layer 6's whole output vs `forward_upto(7)`: relative max <= 5e-5,
  cosine >= 0.999999. (Round 8's absolute 1.526e-4 with |ref|max expected to be
  O(1-10) puts the relative value well inside 5e-5.)
- **W2** layer 1's whole output vs `forward_upto(2)`: relative max <= 5e-5,
  cosine >= 0.999999 (the control; its absolute is 2.098e-5).
- **W3** layer 6's mechanism witnesses still hold their registered bands (tail
  chain <= 1e-4, ffn mix <= 2e-5, ffn norm <= 1e-5, MoE same-row <= 1e-5
  router/MoE bands, post-conv <= 1e-5).
- **W4** the frozen reader prints 0.000 and exits 0.
- Instrument: `--metal-mix --proj --attn --layer {1,6} --tokens 100,...,800`.
- The absolute numbers stay in the record for both layers.

## Falsifiers

- **F1** either layer's relative max > 5e-5 or cosine < 0.999999 -> the chain
  is not faithful at that depth, or the relative instrument is still wrong.
- **F2** a mechanism witness at layer 6 falls outside its band.
- **F3** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not a new mechanism, not the global layers, not the 48-layer loop, not the
served path. It changes the whole-layer gate only; the mechanism witnesses are
unchanged.
