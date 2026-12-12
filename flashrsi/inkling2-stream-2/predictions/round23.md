# Round 23 - the layer-major prefill: read each selected expert once per layer

Written 2026-12-12, before the edit. Round 22 closed the token-major line of
attack: at 350 tokens the prefill draws 134,400 expert slices (350 x 48 x 8),
each ~12.4 MB, and a 4.8 GB cache buys 22.4% of them - 0.75%. The draws are
~7.3 per (layer, expert) pair, so no cache smaller than the layer itself can
turn the order around. Round 19's prediction named the fix: **layers outside,
tokens inside, the layer's experts resident for the whole layer.**

## The round

Add `Inkling2DecodeSession::prefill_batched`: the same per-layer graph, driven
layer-major. For each layer the attention half runs token by token (ascending,
so the K/V cache, the four convolution histories and the block snapshots keep
their exact sequential meaning), then the FFN half runs for every token with
the layer's **union of selected experts** loaded once. A snapshot per boundary
layer per token replaces the token-local `blocks` list. The single-token `step`
and the verified `feed` are unchanged.

## Predictions, with the witness that decides each

P1. **One read per selected pair per layer.** For the 350-token frame the
prefill performs at most 48 x 384 = 18,432 expert-slice reads (the union per
layer cannot exceed the 384 experts), against 134,400 token-major draws - at
least 7.3x fewer. Witness: the same hit/miss/read instrumentation, counting
misses as reads.

P2. **The prefill gets faster in proportion.** The round-21 token-major frame
took 1,349,862.6 ms at 3.85 s/token. At one read per pair the read volume is
48 x 384 x 12.4 MB = 228 GB, and the host moved the token-major 1.26 TB in
1,340 s (0.94 GB/s effective), so the predicted prefill is 240-600 s. The
protocol arithmetic with 2.5 s/token would be 1135 x 2.5 = 2838 s + 1034 s
decode = 3872 s, still marginally over 3600 s; under 2.26 s/token it fits.

P3. **Fidelity is unchanged.** The 8-token chat frame still returns
`<|message_model|><|content_thinking|>The user`, and the probe's 8-position
served-session walk (`--lib-session --text "The quick brown fox"`) still passes
at rel <= 5e-5, cosine >= 0.999999 on the `step` path it exercises. The
batched prefill's own numerics are the same arithmetic in the same order per
token; the first served token is the witness that the prefill lands on the
same distribution.

P4. **The KPI stays 0.000.** The window guard still refuses the 1135-token
protocol prompt; the round does not lift it.

## Falsifiers

- F1: the read count exceeds 18,432 - the union is not being taken (a bug, not
  a design result).
- F2: the prefill does not improve, or the completion changes - the schedule is
  wrong and the round stops at the first divergent token.
- F3: the probe's 8-position walk leaves its bands - the refactor changed the
  decode path, not only the prefill.

## What this round does not claim

Not the window lift, not the KPI, and not the decode path (which is untouched).
It converts the prefill from token-major re-reads to a single pass over the
model's expert bytes per prompt, which is the condition for the protocol to fit
its 3600 s budget.
