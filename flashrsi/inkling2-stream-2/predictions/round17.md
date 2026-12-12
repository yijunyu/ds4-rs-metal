# Round 17 - the whole stack on our own state: 48 layers, then the head

Written 2026-12-12, before the stack code is compiled. Round 15 closed layer 47
with the reference feeding every layer's inputs; round 16 closed the head on
the reference's eight snapshots plus our final row. What has never run is the
chain itself: layer `il`'s eight (or nine) mix states and its residual row
coming from the **GPU's** previous layer rather than from `forward_upto`.

`InklingRef::forward` is exactly `forward_upto(48)` plus the output head, so
`forward(tokens)` and `forward_upto(48)` are the oracles for this round. The
reference's `mix(blocks, cur, query, nq)` includes `cur` as the **last** state
on every call: the attention mix at layer `il` reads the `il/6` pushed snapshots
plus the layer's own input row, and the FFN mix reads the same snapshots plus
the post-attention residual. At full depth that is eight snapshots (pushed at
0, 6, ..., 42) plus the current row, i.e. nine states; the head is the same
nine with `nq = 1`.

## What was read before predicting

- The probe already has every kernel this path needs, each registered in an
  earlier round: `dequant_q4k` + `rms_norm_w_rows` for the embedding row,
  `mix_weights`/`mix_apply` for the mixes, `dense_matvec_q6k`/`q8_0` for
  projections, `conv_taps`/`conv_taps_dynamic`, `scale_clip_rows`,
  `vnorm_heads`, `attn_scores`/`attn_sink_sum`, `sigmoid_mul`, `scale_rows`,
  `router_matvec_f32`, the four expert matvecs, `situ_pair`,
  `expert_matvec_iq4xs`, `residual_add`, and the Q6_K head.
- Layer census: 0-39 take IQ2_XXS or IQ3_XXS gate/up with IQ3_XXS down;
  40-47 take IQ2_S gate/up with IQ4_XS down. The stack's dispatch returns an
  error on any other type, so a wrong expert arm is a hard failure, not a
  silent zero.
- `forward_upto` refuses prompts longer than the 1024-token window; a fresh
  three-token prompt has a zero past for every convolution, so the stack's
  causal conv path is exercised at positions 0, 1, 2 only.
- The head's Q6_K weight is 760 MB; the stack binds it once, after the last
  layer, and runs it on the last of the three rows (the reference returns
  last-position logits only).

## Prediction

The KPI is flat at 0.000: there is still no served graph.

- **W1** the embedding path on the GPU's own state: the Q4_K row dequant is
  **bit-identical** to `dequant_blocks` (max |diff| 0.0) and the
  `token_embd_norm` row is <= 5e-6 absolute, cosine >= 0.999999.
- **W2** the residual stream after 48 layers, with every layer fed by the
  previous layer's GPU output, against `forward_upto(48)`: relative max
  <= 5e-5 of |ref|max and cosine >= 0.999999. Predicted relative in
  **1e-6 .. 2e-5** - the per-layer witnesses were 1.9e-6 .. 2.9e-6 on isolated
  inputs, and 48 serial layers are not a contraction, so the residue can sum.
- **W3** the head on that stream against `forward(tokens)`: relative max
  <= 5e-5 of |logit|max, cosine >= 0.999999, argmax equal. Predicted absorbed
  residue <= 3e-5, i.e. the head does not amplify the stack beyond the band.
- **W4** every layer runs its registered expert arm: 0-39 through
  IQ2_XXS/IQ3_XXS and IQ3_XXS, 40-47 through IQ2_S and IQ4_XS, with no
  "unexpected type" exit. The per-layer t0 expert ids the probe prints are
  the GPU's own (the reference prints none), so selection equality is carried
  by W2 rather than by an id list.
- **W5** the three-token, 48-layer chain plus the 760 MB head finishes in
  under **900 s** on this host (the per-layer dispatch time is printed; this
  is a feasibility bound, not a speed claim).
- **W6** the chain is one process, one command, and exits 0; the frozen KPI
  reader still prints **0.000** and exits 0.

Instrument: `--metal-stack --upto 48 --tokens 32269,11,156558`.

## Falsifiers

- **F1** the embedding row differs -> the Q4_K row feed or the norm weight is
  wrong before the stack starts.
- **F2** the residual diverges at layer 0 or 1 (the printed layer timings and
  the first failing band) -> the mix state list is wrong (a missing `cur`) or
  the block-push rule is off, not the layer kernels (which round 15 closed).
- **F3** the residual holds to ~layer 40 and then diverges -> the IQ2_S
  gate/up or IQ4_XS down dispatch, not the early layers.
- **F4** the residual holds and the logits do not -> the head's nine states or
  the final row, not the stack.
- **F5** the chain exceeds 900 s or the probe is killed -> the per-token,
  per-expert host orchestration (one dispatch and one buffer per expert pair)
  is the cost, and the session needs the batch/cache form before any KPI
  movement.
- **F6** the reader prints anything but 0.000 or exits non-zero -> the KPI
  freeze is broken and that is the round's finding.

## What this round is not

Not the 1024-token stateful session (a fresh three-token prompt, no KV or
convolution carry-over), not the served graph, and not a decode-time
measurement. It is the first full-model GPU forward whose inter-layer inputs
are ours.
