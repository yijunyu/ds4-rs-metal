# Round 26 - the expert matvec, batched across the tokens that share an expert

Written 2026-12-12, before the measurement. Round 25 halved the commits and the
wall gained 6.5%: the commit count was not the binding term. The split is now
383.5 s of execution inside waits and 554.1 s of CPU-side encoding over ~52
dispatches per token-layer, of which the MoE owns 24 (8 experts x gu, situ,
down). Those 24 dispatches per token-layer exist because each expert's matvec
is written for one token's vector.

## The round

Five `_t` kernels (IQ2_XXS, IQ2_S, IQ3_XXS, IQ4_XS matvec; situ pair) decode
`gid` into (token, row), so every token that selected an expert is one
dispatch. The layer groups the tokens by expert (`by_expert`), uploads the
selected tokens' rows as one matrix, and encodes `gu_t -> situ_t -> down_t` per
expert into **one command buffer per layer**. The union is already loaded once
per layer.

## Predictions, with the witness that decides each

P1. **The MoE's dispatch count per layer falls from 8,400 to 3 x |union|.**
At 350 tokens the union is ~222, so ~666 dispatches per layer against 8,400 -
12.6x fewer. Witness: the encoded-dispatch count is not printed, so the
deciding witness is the commit/wait split: the wait should fall by the MoE's
execution share and the CPU by its encoding share.

P2. **The prefill falls to 700-800 s.** Basis: the MoE is 24 of ~52 encodings
per token-layer and most of its execution; removing two thirds of its CPUs and
batching its GPU work should remove ~150-250 s of the 937.6 s.

P3. **The protocol then fits 3600 s.** At 2.1 s/token the 1135-token prefill is
2383 s, the 128 steps are 896 s: 3279 s.

P4. **The 8-token frame is unchanged** - the batched kernels must reproduce the
per-token arithmetic bit-for-bit (same blocks, same order within a row) and the
served tokens are the witness.

P5. **The KPI stays 0.000.** No protocol run, and the window guard still
refuses 1135 > 1024.

## Falsifiers

- F1: the 8-token completion changes - a batched kernel or the grouping is
  wrong; the round stops at that defect.
- F2: the prefill does not improve by at least 10% - the MoE's execution, not
  its dispatch count, is the binding term, and the next round must fuse within
  a token instead.
- F3: a fault under the per-expert buffers (union x K-matrix) - the working set
  is too large and the round reports it.

## What this round does not claim

Not the attention half's per-token dispatches (still ~28 per token-layer), not
the window, and not the KPI. It tests the MoE's dispatch count - the largest
single block - as the next lever.
