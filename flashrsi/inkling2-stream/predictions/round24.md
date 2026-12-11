# Round 24 - one whole layer, and the block stack across the first two

Written 2026-12-11, before the layer section runs.
Rounds 18-23 built and measured every stage of a layer as a stage: the projections and the clip
from the token row, the attention block and its tail, the residual mix, the ffn norm, the routed
MoE and the two convolutions. Each was compared to the reference helper that `forward` calls, on
rows the round itself supplied. What has never been checked is the **composition**: the graph's own
output for a layer, `forward`'s `cur` after `il = 0`, and then the block-stack rule that decides
what layer 1 reads.

This round splits `InklingRef::forward` at the layer boundary - `forward` becomes
`forward_upto(n_layer)` plus the output head, one code path - so the reference can hand the probe
`(cur, blocks)` after any number of layers. The probe then:

- compares its already-built layer-0 GPU chain's output (round 22's `close_buf`) against
  `forward_upto(1).0` - the reference's own layer-0 residual stream, not a hand composition;
- checks the block stack: after layer 0 `blocks` holds exactly the layer's **input** row
  (`push(inp_sa)` at `il % 6 == 0`), and the GPU token-normed row is that state;
- runs layer 1's **two inputs** from the GPU stack on Metal: the attention mix over the one pushed
  state plus `blk.1.attn_norm`, and the ffn mix over the same state plus `blk.1.ffn_norm`, then
  layer 1's q/k/v/rel projections on the GPU row and the clip/vnorm stage;
- witnesses that `forward` itself is unchanged by the refactor: the pre-refactor logits for the
  three tokens are saved (`/Volumes/Data/tmp/r24-ref-forward.bin`, taken at 04:48) and the
  post-refactor run must reproduce them **bit for bit**.

Layer 1's attention arithmetic and its `cur += inp_sa` are **not** in this round: the probe's
attention chain is still written inline for layer 0, and running it for a second layer is the next
round's refactor. What this round establishes is what layer 1 *reads* and what the stack holds.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the served arm still refuses at load; this round closes a layer against the graph, not the graph |

Witnesses, stated as predictions too:

- **W1** the GPU layer-0 chain's output matches `forward_upto(1)`'s `cur` at max |diff|
  **<= 5e-5**, cosine **>= 0.999999**;
- **W2** the block stack after layer 0 (`forward_upto(1)`'s `blocks`, one state) equals the GPU
  token-normed row at max |diff| **<= 5e-6**, cosine **>= 0.999999**;
- **W3** layer 1's attention input (GPU mix over the pushed state with `blk.1.attn_res_query`,
  then `blk.1.attn_norm`) matches `mix_states` + `rms_norm_w` at max |diff| **<= 1e-5**, cosine
  **>= 0.999999**;
- **W4** layer 1's ffn input (GPU mix with `blk.1.ffn_res_query`, then `blk.1.ffn_norm`) matches
  the same helpers at max |diff| **<= 1e-5**, cosine **>= 0.999999**;
- **W5** layer 1's four projections on the GPU row match CPU serial dots on that same row at max
  |diff| **<= 5e-5** each, cosine **>= 0.999999**;
- **W6** layer 1's clip/vnorm stage on the GPU projections matches the reference's clip applied to
  those same projections at max |diff| **<= 2e-6**;
- **W7** the layer-1 input work dispatches in **<= 0.05 s**, and layer 0's whole chain stays inside
  its round-22 bands;
- **W8** the refactor does not move the reference: `--forward` on the three tokens reproduces the
  saved logits **bit for bit**, and the served arm is untouched (reader not re-run, `kpi` null).

## Falsifiers

- **F1** layer 0 above 5e-5 against the graph's own layer output -> a stage that agrees with its
  helper but composes wrongly (an operand, an order or a stack state);
- **F2** the stack state differs -> the push rule or the layer-0 input row;
- **F3** either layer-1 mix above 1e-5 -> a wrong stack state, query or norm placement;
- **F4** a layer-1 projection above 5e-5 -> the row fed to the projections, not the type walk;
- **F5** the refactor moves `--forward` -> the split is not semantics-preserving;
- **F6** a timing band missed;
- **F7** the served KPI moves.

## What this round is not

It is not layer 1's attention or its residual add, not the global layers (`tau`, the three-way mix,
the dynamic conv taps), and not the stateful session. The block stack is exercised at depth one:
`blocks` grows every sixth layer, so its depth-2 and depth-3 forms (layers 6 and 12) are untested.
