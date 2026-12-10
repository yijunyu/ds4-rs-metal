# Round 4 — the graph decodes one token at a time; the KPI stays zero

Written 2026-12-10, before the session code is compiled and before its first measurement.
The round adds the recurrent state that round 3's full-pass forward does not have: a per-layer
K/V cache, the four convolution histories, and the per-token block snapshots. The served arm is
still untouched.

## What was read before predicting

- `llama.cpp` `src/models/inkling2.cpp` and the graph it builds, again, this time for the state
  rather than the arithmetic. The recurrent state is `hparams.n_sconv_channels` wide and
  `n_shortconv_l_cache - 1` deep, and the graph stores it at four channel offsets: K before its
  convolution (0), V before its convolution (`n_embd_k_gqa`), the attention output before
  `attn_post_conv` (`2*n_embd_k_gqa`), and the MoE output before `ffn_post_conv`
  (`2*n_embd_k_gqa + n_embd`). `convolve` reads that history, prepends it to the current token,
  and `build_conv_state_store` writes the new last `n_conv - 1` inputs back.
- The KV cache is the hybrid one: SWA layers see the last `n_swa` keys, global layers see all of
  them. The relative bias is gathered by `pos_q - pos_k`, clamped to the extent (the padded row),
  and the sink still competes as a zero-valued key.
- The `blocks` vector is per token, not per sequence: it starts empty at every token and receives
  the layer input at each `attn_res.block_size` boundary (layers 0, 6, …, 42). So a session carries
  no cross-token block state; it carries only the caches and the four histories.
- Round 3's full-pass forward is the oracle and is already matched to llama.cpp 225a534
  (single token: argmax 11, cosine 0.999980; five tokens: argmax 220, cosine 0.999813,
  top-50 49/50). This round is measured against that oracle, so a state bug shows as a logit
  divergence rather than as a plausible-looking token.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the session is a CPU reference, not the served path; the served arm still refuses at load, and the frozen 1019+128 protocol still cannot run on this reference |

The round's **witnesses**, stated as predictions too:

- **W1** the session's prefill of `[32269, 11, 150084, 150231, 149884]`, one token at a time,
  returns logits whose cosine against the full-pass forward is **>= 0.9999** with the same argmax
  (**220**);
- **W2** decoding the sixth token (220) returns logits whose cosine against the full-pass forward
  on the six-token prefix is **>= 0.999** with the same argmax;
- **W3** each decode step reads about one token's weights, predicted **4-8 GB** and **3-8 s** warm
  per step (round 3's one-token full pass was 5.84 GB / 5.4 s); the five prefill steps are reported
  separately, and their cumulative bytes are expected to be ~5x the one-token figure because the
  dense weights are not cached across tokens;
- **W4** the frozen KPI reader still returns `0.000` with exit 0.

## Falsifiers

- **F1** the session's prefill logits differ (cosine < 0.9999, or argmax != 220) → the per-layer
  state is wrong (a history, a cache slot, or the block snapshot list);
- **F2** the sixth-token logits differ (cosine < 0.999, or argmax != the full pass) → the attention
  cache or the convolution history is wrong, even though the prompt prefix matched;
- **F3** the session panics, refuses, or needs a token id outside the vocabulary → the state code
  is not runnable;
- **F4** the reader exits 3, or reports a rate above 0 → serving changed classification, which this
  round did not intend;
- **F5** a decode step reads more than 2x the one-token full pass (above ~11.7 GB) → the session is
  re-reading the prompt instead of its caches.

## What this round is not

It is not a served path and not a Metal kernel. It removes the prompt-length recompute from the
reference graph and gives the served port the state it needs, but the KPI cannot move until the
server owns a decode graph and the expert cache owns the expert stream. The 3-8 s per step is the
CPU reference's cost, not a streaming estimate.
