# Round 3 — M2: the graph emits one token; the KPI stays zero

Written 2026-12-10, before the round's served measurement and before the first forward pass.
The round **does** change the engine (a CPU reference forward for `inkling2` and a probe mode),
but it does not add a served decode path.

## What was read before predicting

- The authoritative graph is `llama.cpp`'s `src/models/inkling2.cpp` (457 lines), read in full on
  this box. Every mechanism the port must copy is named there: `clip` (per-channel scale, row L2
  capped), `mix` (RMS-normalised attention over the residual stream snapshots of earlier blocks,
  learned queries, scale `1/sqrt(n_embd)`), `convolve` (causal 4-tap SSM-style convolution over
  K, V, attention output and FFN output, with input-dependent taps on the full-attention layers),
  SITU expert activation, per-query sink logits folded into the relative-position bias table, and
  `tau = 1 + alpha*log(max(1, (pos+1)/floor))` multiplying Q and R on the global layers.
- The relative-position bias is a learned table `[16, 1024]` projected to `[age, head]`, minus the
  sink per head, gathered by `age = query_pos - key_pos` and clamped to the extent (the padded row
  1024 is the out-of-extent bias). It is **added to the logits** before the softmax, not to K.
- The 8 global layers carry `attn_q/k/v_inp_norm` and `attn_k/v_conv_proj`; the 40 sliding-window
  layers carry a single `attn_norm`. Both are needed for a token that is the model's token, so the
  round cannot truncate the stack at one block.
- One forward is **cheap in compute and expensive in bytes**: ~4.7 G dense weight elements plus
  8 selected experts per layer (~3.7 GB) plus the 201,024-row LM head (~0.76 GB). At the measured
  **244 MB/s** single-stream drive that is ~35-60 s per token cold. The frozen reader asks for a
  1019-token prefill and 128 tokens three times; that cannot complete inside its HTTP timeout, so
  the served arm must keep refusing and the reader must keep classifying a load refusal.
- The metadata carries `inkling2.vocab_size_unpadded = 200058`; the LM head is 201,024 rows and
  must be sliced. The GGUF also carries `inkling2.mlp_gate_softcap` / `mlp_up_softcap`, which
  `llama.cpp` does not read; the port follows the reference graph, not the unused keys, and says so.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the served arm still refuses at load (no served graph, no expert cache); one CPU token costs tens of seconds, and the frozen protocol cannot finish inside the reader's timeout |

The round's **witnesses**, stated as predictions too:

- **W1** `inkling2_probe --forward --tokens <ids>` runs the full 48-layer graph for the given token
  ids, prints `token <id>` with `id < 200058`, and exits 0;
- **W2** that id equals the argmax of `llama.cpp`'s logits for the same token ids
  (`llama-debug --save-logits`, CPU backend), and our logits' cosine against llama.cpp's is
  **>= 0.99** with top-50 overlap **>= 48/50**;
- **W3** the probe prints a per-token wall time, predicted **20-300 s** on a cold page cache, and
  the bytes it read are consistent with ~8-13 GB;
- **W4** the frozen KPI reader still returns `0.000` with exit 0.

## Falsifiers

- **F1** the probe exits non-zero, or prints no token → the graph does not run;
- **F2** the token id is `>= 200058` → the LM-head slice is wrong;
- **F3** the id differs from llama.cpp's argmax → the graph disagrees with the reference; the round
  then reports the divergence, not a token;
- **F4** the logit cosine is below 0.99 → a mechanism is misread (bias gather, convolution tap
  order, SITU constants, expert weight normalisation);
- **F5** the reader exits 3 → serving changed classification, which this round did not intend;
- **F6** the reader reports a rate above 0 → a served path exists that this round did not add.

## What this round is not

It is not a served decode, not a Metal kernel, and not the expert cache. It is the first point at
which the engine produces a token *at all*, and the first point at which its logits can be compared
against an independent implementation instead of being inspected for plausibility.
