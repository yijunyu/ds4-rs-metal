# Round 10 - the global layer's attention inputs and projections

Written 2026-12-11, before the code is compiled. Rounds 1-9 closed the sliding
layers (0, 1, 6) whole on the Metal chain, with the whole-layer gate now
relative (layer 6: 1.015e-6, cosine 1.0). The global layers (5, 11, ..., 47)
differ at the very front of the attention: **three** learned mix queries (q, k,
v), **three** separate input norms instead of one `attn_norm`, a rel projection
from the q row, and next round the dynamic convolution taps and the tau
scaling. This round puts the global input stage on Metal.

## What was read before predicting

`llama.cpp` `src/models/inkling2.cpp` (the authoritative graph):
- `attn_res_query` is `{n_embd, is_swa ? 1 : 3}`; the global mix yields three
  contiguous rows per token, taken as `inputs[0..2]`.
- Global layers carry **no** `attn_norm`; they have `attn_q_inp_norm`,
  `attn_k_inp_norm`, `attn_v_inp_norm`, each RMS-norming its own row (eps
  `f_norm_rms_eps`). Sliding layers use one `attn_norm`.
- `Qcur = wq(inputs[0])`, `Kcur = wk(inputs[1])` then the dynamic conv,
  `Vcur = wv(inputs[2])` then the dynamic conv, `Rcur = attn_rel(inputs[0])`.
- The taps for the K/V convolutions come from `attn_k_conv_proj` and
  `attn_v_conv_proj` applied to the same `inputs[1]`/`inputs[2]`; the tau
  scaling is applied **after** the clips (round 11's subject with the conv).

## Prediction

The KPI is flat at 0.000 (no served path is added).

- **W1** the nq=3 mix over the real two-state stack (`blocks + cur` from
  `forward_upto(5)`, `blk.5.attn_res_query`) matches `mix_states` on all three
  queries: max |diff| <= 2e-5, cosine >= 0.999999.
- **W2** the three input norms on the GPU's mixed rows
  (`attn_q_inp_norm`/`attn_k_inp_norm`/`attn_v_inp_norm`) match `rms_norm_w`
  on the same rows: max |diff| <= 1e-5 each.
- **W3-W6** q (`attn_q`, row 0), k (`attn_k`, row 1), v (`attn_v`, row 2) and
  rel (`attn_rel`, row 0) projections on the normed rows match the CPU
  dequantise-then-dot oracle at max |diff| <= 1e-3, cosine >= 0.999999.
- **W7** the frozen reader prints 0.000 and exits 0.
- Instrument: `--global-in --layer 5 --tokens 100,...,800`.

Layer 5 is global (`is_global`, the pattern being 5, 11, ..., 47) and a
non-boundary layer (`5 % 6 != 0`). The dynamic conv, tau, the block, the tail
and the MoE are round 11; this round stops at the projections.

## Falsifiers

- **F1** any W1-W6 band miss -> the global input stage misreads a real tensor.
- **F2** `attn_q_inp_norm`/`attn_k_inp_norm`/`attn_v_inp_norm` are missing, or
  a projection tensor is outside Q6_K/Q8_0.
- **F3** layer 5 is not global -> the pattern reading is wrong.
- **F4** the reader exits non-zero or prints anything but 0.000.

## What this round is not

Not the dynamic convolution, the tau scaling, the block, the tail or the MoE of
a global layer; not the 48-layer loop; not the served path.
