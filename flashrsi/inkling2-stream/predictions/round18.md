# Round 18 - the convolution and the clip/norm mechanisms on Metal

Written 2026-12-11, before the kernels run.
Rounds 10-17 closed every quantisation type the graph reads. The mechanisms are next, and the
first one is the causal **4-tap short convolution** every layer applies to K and V (and to the
attention output and the MoE output). It is the only recurrent path inside a layer: the reference
reads `w[c*k + j]` (channel-major, taps contiguous) and `out = (cur + sum_j w[c*k+j]*cur[t+j-k+1])
/ sqrt((dynamic?2:1)*k + 1)`, with the input-dependent taps on the 8 global layers.

Smaller mechanisms sit on the same rows:

- **Q and R row-L2 clips**: per-channel scale (`attn_q_clip`, `attn_rel_clip`) then an L2 cap at
  22.627417 / 8.0;
- **V per-head RMS norm**: each 128-value head row is normalised, independently of the clip.

This round ports those three row/tap mechanisms and checks them against the reference forward's
own helpers (`convolve`, `clip_row`, `rms_norm_plain`), on Layer 0's real projections for three
token ids (32269, 11, 156558).

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the served arm still refuses at load; this round adds kernels, not a served graph |

Witnesses, stated as predictions too:

- **W1** the static 4-tap convolution on Layer 0's `attn_k_conv` and `attn_v_conv` weights
  (3 tokens, zero history) matches `InklingRef::convolve` at max |diff| **<= 1e-6**;
- **W2** the dynamic-tap branch (Layer 5's `attn_k_conv` weights, synthetic per-token taps over
  the same K/V inputs) matches the same helper at max |diff| **<= 1e-6**;
- **W3** the scale-then-L2-clip over Layer 0's Q (48 rows x 128) and R (48 rows x 16) matches the
  forward's per-row operations at max |diff| **<= 1e-5**;
- **W4** the per-head RMS norm over Layer 0's V (8 rows x 128) matches `rms_norm_plain` at
  max |diff| **<= 1e-6**;
- **W5** no served change: the reader is not re-run, `kpi` is null, the measured KPI stays **0.000**.

## Falsifiers

- **F1** a convolution mismatch above 1e-6 -> the tap order, the history direction or the epilogue
  scale was misread;
- **F2** a clip mismatch above 1e-5 -> the scale is applied before the cap in the wrong order, or
  the cap's `(threshold / (norm + 1e-6)).clamp(0,1)` is not reproduced;
- **F3** a norm mismatch above 1e-6;
- **F4** a missing or differently shaped tensor (`attn_k_conv`, `attn_v_conv`, `attn_q_clip`,
  `attn_rel_clip`, `attn_norm`);
- **F5** the served KPI moves.

## What this round is not

It is not the relative-position bias, the sink softmax or the value-weighted sum, and it is not the
whole attention block. Those are the next round; this one is the mechanisms that operate on single
rows or on the token axis, where a bug is cheap to localise.
