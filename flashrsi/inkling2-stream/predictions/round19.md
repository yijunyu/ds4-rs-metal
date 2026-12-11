# Round 19 - the attention block: relative-position scores, the sink, and the value sum

Written 2026-12-11, before the kernels run.
Round 18 ported the mechanisms that act on single rows (clips, V norm) and on the token axis
(the 4-tap convolution). What is left of the attention block is the part that couples them:

- **scores**: per (token, head, key) `(q.k)/sqrt(128) + dot(rel_bias[age], r[t][h])`, with the
  relative row masked to zero when `age >= rel_extent` and the key masked when it is outside the
  sliding window (layer 0 is a sliding layer; with 3 tokens the window is not exercised). The
  reference computes the bias after the scaled dot and adds it unscaled;
- **the sink**: one virtual key per (token, head) whose logit is `attn_sink_proj.mv(in_q[t])[h]`
  and whose value is zero. It takes softmax probability away from the keys and contributes no
  value, so `p_k = exp(s_k) / (sum_j exp(s_j) + exp(sink))`;
- **the value sum**: `attn[t][h] = sum_k p_k * v[k][kv_head(h)]`.

To give the port a single authoritative oracle, the reference's attention block is now a method
(`InklingRef::attention_block`) that `forward` itself calls, so the probe compares the Metal
kernels against the exact code path the reference forward runs, not a copy of it. The method can
also emit the padded `[t][h][n_tok]` scores so a score mismatch can be localised before it
propagates through the softmax.

The probe checks the chain in two steps, on layer 0's real projections for tokens
32269 / 11 / 156558:

1. `attn_scores` against the block's scores;
2. `attn_sink_sum` over the **CPU** scores against the block's attention rows (isolates the
   softmax/sink/sum), and then the full chain `attn_scores -> attn_sink_sum` against the same rows.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the served arm still refuses at load; this round adds kernels, not a served graph |

Witnesses, stated as predictions too:

- **W1** the GPU scores over 3 tokens x 48 heads x 3 keys match the block's scores at
  max |diff| **<= 1e-4**, cosine **>= 0.999999** (the band covers the contract-vs-separate rounding
  seen in round 18 on 128-term dots);
- **W2** `attn_sink_sum` over the CPU scores matches the block's attention rows at max |diff|
  **<= 2e-5**, cosine **>= 0.999999**;
- **W3** the full chain matches the same rows at max |diff| **<= 1e-4**, cosine **>= 0.999999**;
- **W4** each dispatch (scores, sink-sum) is **<= 0.005 s**;
- **W5** no served change: the reader is not re-run, `kpi` is null, the measured KPI stays **0.000**.

## Falsifiers

- **F1** a score mismatch above 1e-4 -> the bias is added after/before the wrong scale, the age
  row or the head's `r` slice is indexed wrongly, or the kv-head mapping is wrong;
- **F2** the sink-sum mismatch above 2e-5 with correct scores -> the sink logit is scaled, included
  in the value sum, or dropped from the denominator;
- **F3** the chain exceeds its band with W1 and W2 realised -> an interaction (buffer layout,
  masking) rather than a mechanism;
- **F4** a dispatch above 0.005 s -> it works but is not yet a lever;
- **F5** the served KPI moves.

## What this round is not

It is not the output gate (`attn_gate` sigmoid), the output projection, the post-convolution, the
residual rule, the MoE, or the served graph. It is also not the f16 norms: `attn_rel_bias` and the
clip tables are read as f32 and dequantised on the host. The window mask (`kmin`) is implemented
but only exercised at 3 tokens, where `kmin = 0`; the `age >= rel_extent` mask likewise needs a
sequence longer than 1024 and is not exercised here.
