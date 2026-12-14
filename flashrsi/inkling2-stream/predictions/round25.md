# Round 25 - two whole layers: layer 1's attention, residual and MoE

Written 2026-12-11, before the two-layer section runs.
Round 24 closed layer 0 against the graph and left layer 1 reading its inputs from a stack the GPU
now holds. What layer 1 still needs is its own **attention**: the block, the output gate, the output
projection and the 4-tap post-convolution - the same chain the probe has run for layer 0 since round
20, but written inline for `blk.0`. This round adds a compact, layer-parameterised chain (sinks
included: the sink projection is a matvec the probe had been taking from the reference) and runs it
twice: once on layer 0's clipped projections as a self-check against the existing chain, once on
layer 1's. Then the block rule adds layer 0's output (`il % 6 != 0`), and layer 1's FFN runs on its
two states.

The close is the graph's own two-layer output, `forward_upto(2).0`: layer 0 -> stack push -> layer 1
attention (mix of the pushed row and layer 0's output) -> tail -> `cur += inp_sa` -> ffn mix of the
pushed row and `cur` -> MoE -> `ffn_post_conv` -> add.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | two layers are not a served graph; the arm still refuses at load |

Witnesses, stated as predictions too:

- **W1** the new chain on layer 0's inputs matches the round-20 chain's tail at max |diff|
  **<= 2e-6** (both are GPU chains on the same clipped projections);
- **W2** layer 1's tail matches `attention_tail(1, ...)` on the same inputs at max |diff|
  **<= 5e-6**, cosine **>= 0.999999**;
- **W3** the layer-1 residual add (`tail + layer 0's output`) is **bit-exact** against the CPU add
  of the same operands;
- **W4** layer 1's ffn input (2-state mix with `blk.1.ffn_res_query`, then `blk.1.ffn_norm`) matches
  the reference at max |diff| **<= 2e-5**, cosine **>= 0.999999**;
- **W5** layer 1's routed MoE (eight experts of `blk.1.*`) matches `moe_sel(1, ...)` at max |diff|
  **<= 1e-4**, cosine **>= 0.999999**, ids equal;
- **W6** layer 1's output (`ffn_post_conv` + add) matches `forward_upto(2).0` at max |diff|
  **<= 5e-5**, cosine **>= 0.999999**;
- **W7** layer 1's attention chain **<= 0.05 s** and its MoE segment **<= 0.5 s**;
- **W8** no served change: the reader is not re-run, `kpi` is null, the KPI stays **0.000**, and the
  reference is untouched this round.

## Falsifiers

- **F1** the chain's layer-0 tail differs from round 20's -> the chain drops a term (the sink, the
  gate, the post-conv residual or the scale);
- **F2** layer 1's tail above 5e-6 -> the per-layer weights (rel bias, gate, output, post-conv) or
  the sinks, which now come from the GPU;
- **F3** the residual not bit-exact -> operand order or a stray scale;
- **F4** the ffn input above 2e-5 -> the second state (layer 1's `cur`) is not what `forward` uses;
- **F5** the MoE above 1e-4 with the ids equal -> the `blk.1.*` expert types differ from layer 0's;
- **F6** the two-layer close above 5e-5 with W1-W5 realised -> an error that only appears when the
  layers are composed (a state carried wrong across the boundary);
- **F7** a timing band missed;
- **F8** the served KPI moves.

## What this round is not

Not the global layers (`tau`, the three-way mix, the dynamic conv taps), not a stack of depth 2
(that starts at layer 6), and not the session. Two layers is the smallest chain where a state
crosses a layer boundary, which is what the round is for.
