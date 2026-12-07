# Round 11 -- prediction, written before reading the tensor table

**Context.** The operator chose path (1): implement `inkling2` in the streaming
`ds4_metal` engine. `CLOSING-ANSWER.md` addendum 3 prices that at ~5,000-6,000 lines by
the GLM-5 precedent, and justifies it with one sentence of geometry: *"48 blocks, 384
experts with top-8 routing, 3.15 GB of experts touched per token."*

**That sentence has never been checked against the file, and the whole path rests on it.**
It came from round 5's placement arithmetic, where 3.15 GB was the figure for one block's
experts as a whole. If the per-token working set under the streaming discipline does not
fit in this host's Metal working set, path (1) dies on the same wall as llama.cpp -- and it
dies after days of engine work rather than before. So this round reads the GGUF tensor
table and computes the number, before any engine code is written.

## Metric

`inkling2_streaming_working_set_gb` -- peak resident bytes the streaming discipline needs:
everything that must stay resident, plus the expert slices one token touches.

**Predicted: 42.8 GB. Band [40, 60] GB.**

Derivation, stated so it can be wrong in a specific place:

- non-expert weights (attention, shared experts, embeddings, norms, output): **39.6 GB**,
  the figure round 5 used for the GPU-resident remainder;
- per block, all 384 experts total **3.15 GB**, so top-8 of 384 is `8/384 x 3.15 GB` =
  **65.6 MB** per block per token;
- across 48 blocks that is **3.15 GB** per token of expert slices -- the same number as one
  block's full expert set, which is a coincidence of `48 x 8 / 384 = 1` and not a
  derivation, so it is worth saying out loud before it gets quoted as a law;
- total **39.6 + 3.15 = 42.75 GB**, against this host's measured
  `recommendedMaxWorkingSetSize` of **115,448.73 MB = 115.4 GB**.

If that holds, the streaming path has **2.7x** headroom, which is what makes a 5,000-6,000
line job worth starting.

## Falsifiers, registered before the read

1. **Resident alone too big.** If the non-expert tensors sum above 115.4 GB, path (1) is
   dead on this host for the same reason llama.cpp is, and the operator's choice must be
   revisited immediately rather than in a week.
2. **Experts not separably sliceable.** The GLM-5 machinery depends on per-expert
   *no-copy* slices into the weight file. If `inkling2` stores a block's experts as one
   fused tensor whose per-expert rows are interleaved, or if expert tensors straddle shard
   boundaries in a way that defeats a single mmap window, then "the risky part is already
   solved" is false for this model and the line estimate is not transferable.
3. **The 3.15 GB figure is wrong.** It was derived for a *placement* argument where only
   the total mattered, so a factor of top-k was never needed. If the tensor table puts a
   block's experts materially away from 3.15 GB, both the prediction and addendum 3's
   justification move.
4. **An unaccounted per-token structure.** DeepSeek-V4.1-Flash needed an *indexer*, scored
   separately from attention; if `inkling2` carries something analogous whose weights are
   per-token and large, it lands in the resident set and the band is wrong.

## What this round deliberately does NOT do

It writes no engine code and claims no decode rate. It establishes whether the geometry
path (1) was priced on is the geometry in the file. A fit is a precondition, not a result:
even at 42.8 GB, the 11-38x thrash that round-5-era work measured for a non-fitting model
indexed out of one big resident buffer is a property of the *access pattern*, which this
round does not touch.

## Method

Parse the GGUF tensor table of all 5 shards directly (name, type, shape, offset) and
classify by name. Sum per class. Report byte counts, not reputations, and verify the
per-shard totals against the on-disk file sizes so a parse error cannot pass as a result.
