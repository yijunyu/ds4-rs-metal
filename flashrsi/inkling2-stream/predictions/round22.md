# Round 22 - the routed MoE on the layer's own ffn input

Written 2026-12-11, before the MoE section runs.
Round 13 measured the MoE mechanisms (F32 router, top-8 with the `exp_probs_b` bias, the
IQ2_XXS gate/up matvec, SITU, the IQ2_XXS/IQ3_XXS down matvec, the renormalised weights) with a
**synthetic** input row and the probe's own CPU oracle. This round binds the same mechanisms to the
layer's **real** ffn input and to the reference's own method.

Layer 0's ffn input is fully determined by the pieces already on Metal: the block rule pushes
`inp_sa` instead of adding it, so `cur` is the attention tail (round 20's GPU output); the ffn mix
reads one state (softmax degenerates to 1), then the ffn norm, the router and eight experts. The
tail of the layer is the 4-tap `ffn_post_conv` and the residual add `ffn_inp + conv`.

The oracle is `InklingRef::moe_sel` (made public here: it returns the output **and** the selected
ids), and `InklingRef::router_logits` (new) for the router alone, on the CPU-produced ffn input.
The comparison is therefore end to end for the FFN half of a real layer: GPU ffn mix -> GPU norm ->
GPU router -> selection -> GPU experts -> GPU post-conv -> GPU add, against the reference methods
that `forward` itself calls.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the served arm still refuses at load; this round wires mechanisms, not a served graph |

Witnesses, stated as predictions too:

- **W1** the ffn mix (1 state) plus the ffn norm on 3 x 4,608 values matches
  `mix_states` + `rms_norm_w` at max |diff| **<= 1e-5**, cosine **>= 0.999999**;
- **W2** the 384 router logits from the GPU ffn input match `router_logits` at max |diff|
  **<= 1e-5**, and the top-8 ids from the GPU logits equal `moe_sel`'s ids **exactly**;
- **W3** the routed MoE output (eight experts, real weights) matches `moe_sel` at max |diff|
  **<= 1e-4**, cosine **>= 0.999999**;
- **W4** the FFN close (`ffn_post_conv` + the residual add, from the GPU MoE output) matches the
  reference's `convolve` + add at max |diff| **<= 1e-5**;
- **W5** the router dispatch is **<= 0.010 s** and the whole GPU MoE segment (router + 3 tokens x
  8 expert triples, each committed and waited) is **<= 0.5 s**;
- **W6** no served change: the reader is not re-run, `kpi` is null, the measured KPI stays **0.000**.

## Falsifiers

- **F1** a mix/norm mismatch above 1e-5 -> the 1-state softmax or the norm's placement is wrong;
- **F2** the selected ids differ -> the router logits, the sigmoid+bias key or the tie-break order;
- **F3** the MoE output above 1e-4 with W2 realised -> the expert type dispatch (IQ3_XXS downs),
  SITU or the weight renormalisation;
- **F4** the close above 1e-5 -> the post-conv's residual/scale or the add's operand order;
- **F5** a timing band missed -> it works but is not yet a lever;
- **F6** the served KPI moves.

## What this round is not

It is not the global layers' tau scaling, not the block-stack bookkeeping across layers, not the
session (KV cache, convolution histories) and not the served graph. Layer 0's ffn mix has one
state, so the multi-state ffn mix is not exercised here (the attention mix's 2- and 9-state forms
were round 21). The expert weights are read through `raw_expert` and dequantised per (token,
expert) with no cache, so the dispatch times are not the served ones; the cache is a later
concern.
