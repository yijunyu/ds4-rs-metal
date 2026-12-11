# Round 20 - the attention tail: gate, output projection, post-convolution

Written 2026-12-11, before the kernels run.
Round 19 closed the attention block. What a layer does with its rows afterwards is three steps:

- **output gate**: `g = attn_gate.mv(in_q[t])` (Q6_K, 6,144 x 4,608) then
  `attn[t][i] *= sigmoid(g[i])` elementwise;
- **output projection**: `attn_output` is Q6_K in the transposed orientation (4,608 rows x 6,144
  columns), so this is the round-16 Q6_K matvec with a 24-block row instead of 18;
- **post-convolution**: the same causal 4-tap convolution as round 18, but over the model width
  (4,608 channels) instead of the KV width (1,024).

As in round 19, the reference tail is extracted into `InklingRef::attention_tail` (gate, output
projection, post-conv) and `forward` calls it, so the end-to-end oracle is the reference's own code
path. The probe starts the tail from the **GPU attention rows of round 19's chain** (not from CPU
rows), so the measured difference isolates the tail's three mechanisms.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the served arm still refuses at load; this round adds kernels, not a served graph |

Witnesses, stated as predictions too:

- **W1** the gate step (Q6_K matvec over `blk.0.attn_gate.weight` + the sigmoid multiply) matches
  the dequantise-then-dot oracle at max |diff| **<= 2e-5** over 3 x 6,144 values;
- **W2** the output projection (Q6_K matvec over `blk.0.attn_output.weight`, 4,608 x 6,144) matches
  its oracle at max |diff| **<= 2e-5**, cosine **>= 0.999999**;
- **W3** the 4,608-channel post-convolution matches `InklingRef::convolve` on the same input at
  max |diff| **<= 1e-5** (round 18 measured the contraction difference at 3.8e-6 on 1,024
  channels; this is the same formula at 4,608);
- **W4** the whole tail (GPU gate -> GPU projection -> GPU post-conv, starting from round 19's GPU
  attention rows) matches `attention_tail` at max |diff| **<= 1e-4**, cosine **>= 0.999999**;
- **W5** each dispatch of the gate matvec and the projection matvec is **<= 0.010 s**;
- **W6** no served change: the reader is not re-run, `kpi` is null, the measured KPI stays **0.000**.

## Falsifiers

- **F1** a gate mismatch above 2e-5 -> the sigmoid kernel or the gate's row orientation is wrong;
- **F2** a projection mismatch above 2e-5 -> the 24-block row or the transposed orientation is
  misread;
- **F3** a convolution mismatch above 1e-5 -> the 4,608-channel indexing differs from 1,024;
- **F4** the tail chain exceeds 1e-4 with W1-W3 realised -> a layout/ordering interaction;
- **F5** a dispatch above 0.010 s -> it works but is not yet a lever;
- **F6** the served KPI moves.

## What this round is not

It is not the block residual rule (`blocks.push` every `attn_res_block_size` layers), the MoE
residual path, the f16 norms, the session state or the served graph. Layer 0 is a non-global layer,
so the global layers' `tau` scaling and dynamic conv taps are not part of this check; they were
covered (dynamic taps) in round 18.
