# Round 18 - the incremental session: one token at a time, with state

Written 2026-12-12, before the session code is compiled. Round 17 ran all 48
layers on the GPU's own inter-layer state, but it was still a **full pass**: a
fresh prompt, every layer recomputed from the embedding row, no KV cache, no
convolution history, no position. The served graph needs the other form: one
token at a time, with the per-layer K/V cache, the four pre-convolution
histories, the current token's block snapshots, and the absolute position that
drives the global layers' tau and the sliding-window cut.

The reference already has that form: `InklingRef::session()` /
`InklingSession::decode(token)` carries exactly those states and returns the
unpadded logits. It is the session oracle. `forward(tokens)` remains the
independent oracle at any prefix that fits the 1024-token window.

## What was read before predicting

- `InklingSession::decode` clears the block stack at the start of **every**
  token, then for each layer runs `layer_step`: mix over the block snapshots
  plus the current row, the projections, the K/V convolutions fed by the last
  `k-1` pre-convolution rows, clip/normalise, then the current K/V join the
  cache and one query attends over `kmin..=pos` (`kmin = pos-1023` on the 40
  sliding-window layers, `0` on the 8 global layers), then the gate/tail
  convolution with the last `k-1` attention-output rows, the block push or
  residual add, the FFN mix over the snapshots plus the post-attention row,
  the routed experts, and the FFN post-convolution with the last `k-1` MoE
  rows.
- `pos` enters the global layers' tau
  (`1 + 0.1*ln(max((pos+1)/128000, 1))`), which is identically 1.0 for every
  position below 128,000 - so this round exercises the position *plumbing*
  but not a tau change.
- The probe already has every kernel the per-layer step needs at `n_tok = 1`;
  what is new is the single-query **decode attention** over a cached K/V set
  (scores, age bias, sink, softmax, V-weighted sum) and the host-side state
  bookkeeping.
- The 12-token prompt is `32269,11,156558,100,200,300,400,500,600,700,800,900`
  (all inside the unpadded vocabulary). It crosses the block boundaries at
  layers 0 and 6 and gives layers 7-11 two snapshots to mix.

## Prediction

The KPI is flat at 0.000: nothing is served yet.

- **W1** the GPU session and the CPU `InklingSession` agree at **all 12
  positions**: relative max <= 5e-5 of |logit|max, cosine >= 0.999999, argmax
  equal. Predicted relative in **1e-6 .. 2e-5** (the session's cached dense
  weights and the GPU kernels differ only in summation order).
- **W2** at positions **0, 5 and 11** the GPU session agrees with the
  independent full-pass oracle `forward(tokens[..=i])`: relative <= 5e-5,
  cosine >= 0.999999, argmax equal. Position 0 checks the one-token layer 0
  path, 5 the second block and the first global layer (5), 11 the two-snapshot
  mixes.
- **W3** the decode-attention kernel at the 1024 boundary: with 1030 cached
  rows a query at absolute position 1029, both the sliding-window view (the
  last 1024 rows, the oldest visible age 1023) and the global view (all 1030
  rows, ages up to 1029) match a CPU loop over the same rows: relative
  <= 5e-5, cosine >= 0.999999; the host's `kmin = 6` is printed. This is the
  window cut witnessed at the kernel level; the full-model >1024 session is
  not this round.
- **W4** all 12 steps complete with finite logits and the session advances
  `pos` to 12; per-step wall time is printed, and the session runs one layer
  pass per token (not a prefix replay). No time bound is claimed.
- **W5** the frozen reader prints **0.000** and exits 0.

Instrument: `--metal-session --tokens 32269,11,156558,100,200,300,400,500,600,700,800,900`.

## Falsifiers

- **F1** position 0 differs -> the one-token embedding/head/layer-0 wiring,
  not the cache (nothing is cached yet).
- **F2** the divergence starts at a block boundary (layer 6, 12, ...) -> the
  snapshot push or the mix's `cur` state, not the K/V cache.
- **F3** the divergence grows with the position -> the K/V cache rows, the
  convolution histories, or their ordering.
- **F4** only the global-layer positions (5, 11, ...) differ -> tau, the
  dynamic convolution taps, or the per-layer input norms.
- **F5** the attention kernel test fails while the 12-token positions hold ->
  the 1024-row view/padding, not the model state.
- **F6** the reader prints anything but 0.000 or exits non-zero -> the KPI
  freeze is broken and that is the finding.

## What this round is not

Not a >1024-token full-model session (a 1030-row attention-kernel test is), not
the batch prefill that would make the 1019-token fixture affordable, not the
served graph, and not a KPI movement.
