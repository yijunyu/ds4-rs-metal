# Round 2 - layer 1's attention projections from the GPU-built input

Written 2026-12-11, before the code is compiled. Round 1 put layer 1's
attention input (the mix over the real block stack + `attn_norm`) on Metal and
matched the reference at 1.097e-5 / 2.193e-5. This round closes the next link:
the q, k, v and rel projections run on **the GPU's own normed row**, not on a
synthetic vector, and are compared with the reference's projections of the
reference's row.

## What was read before predicting

`--metal-q6k --layer 1` and `--metal-q8 --layer 1` on the five-shard set:
`blk.1.attn_q.weight` is Q6_K (6,144 rows x 4,608, 18 blocks/row, 8.106e-6 on a
synthetic x), `blk.1.attn_k`/`attn_v` are Q8_0 (1,024 rows, 144 blocks/row,
~7e-6), `blk.1.attn_rel.weight` is Q8_0 (768 rows, 5.007e-6). Those modes run
on `sin(0.017 i)`; no projection has been run on a real token row.

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** q (`blk.1.attn_q`, Q6_K) on the GPU normed rows vs the reference's
  q on the reference's rows: max |diff| <= 1e-3, cosine >= 0.999999.
- **W2** k (Q8_0) the same.
- **W3** v (Q8_0) the same.
- **W4** rel (Q8_0, 768 rows) the same.
- **W5** the round-1 mix and norm witnesses still print and hold (the chained
  input is the same 8-token, 2-state set).
- **W6** the frozen reader prints 0.000 and exits 0.
- Instrument: `--metal-mix --proj --layer 1 --tokens 100,200,300,400,500,600,700,800`.

The chain deliberately includes round 1's error: the GPU's 2.2e-5 input
difference propagates through a 4,608-column projection, so the projection
differences are expected to be a few e-5, not the synthetic-input 5e-6-8e-6.
The 1e-3 band is the campaign's dense-projection band.

## Falsifiers

- **F1** any projection max |diff| > 1e-3 or cosine < 0.999999 -> the chained
  input or a projection kernel misreads the real row.
- **F2** a tensor is not the census's type (q Q6_K; k/v/rel Q8_0) -> the model
  reading is wrong.
- **F3** layer 1 is not sliding / the query set is not one row -> the shape
  reading is wrong.
- **F4** the reader exits non-zero or prints anything but 0.000 -> serving
  changed classification.

## What this round is not

Not the convolution/clip/scores/tail of layer 1, not the residual or MoE, not
the 48-layer forward, not the served path.
