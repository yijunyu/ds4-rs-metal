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

---

# Outcome -- the prediction is REFUTED by 4.4x, and both numbers it was built on were wrong

**Measured: 9.688 GB. Predicted 42.8 GB, band [40, 60]. UNREALISED.**

The parse is self-verifying: each shard's tensor bytes, taken from the tensor table and
cross-checked by the type traits, sum to its data section exactly -- 190,572,195,072 B of
tensors against 190,572,219,648 B of data sections, the 24,576 B difference being 32-byte
inter-tensor alignment over 1,092 tensors. Shard 1 holds 0 tensors; it is a pure header.
The quant traits were *measured*, not looked up: bytes-per-256 came out at exactly 66, 82,
98, 136, 144, 210, 272, 1024 and 512 with no remainder, identifying IQ2_XXS, IQ2_S,
IQ3_XXS, IQ4_XS, Q4_K, Q6_K, Q8_0, F32 and BF16.

| quantity | round 5's figure, which priced path (1) | measured here |
|---|---|---|
| non-expert weights (resident) | 39.6 GB | **5.839 GB** |
| one block's experts | 3.15 GB | **3.849 GB average** (3.66 GB in 40 blocks, 4.78 GB in 8) |
| per-token expert slices (top-8 of 384, 48 blocks) | 3.15 GB | **3.849 GB** |
| streaming working set | 42.8 GB predicted | **9.688 GB** |

**Both of round 5's terms were wrong, and their sum was right.** 48 x 3.15 + 39.6 =
190.8 GB, within 0.2 GB of the file's true 190.6 -- while the true decomposition is
184.73 + 5.84. The errors compensate at +33.5 and -33.8 GB. A decomposition that
reproduces a known total is not thereby validated, and I propagated it without checking
because the total checked out.

## Falsifier 1: does NOT fire -- and the headroom is 11.9x, not 2.7x

9.688 GB against the measured `recommendedMaxWorkingSetSize` of 115.4 GB. The context the
KPI needs is not a constraint either:

| ctx | KV f16 (0.188 MB/token) | total | fits 115.4 GB |
|---|---|---|---|
| 8,192 | 1.61 GB | 11.30 GB | yes, 10.2x |
| 32,768 | 6.44 GB | 16.13 GB | yes, 7.2x |
| 131,072 | 25.77 GB | 35.46 GB | yes, 3.3x |
| 262,144 | 51.54 GB | 61.23 GB | yes, 1.9x |
| 1,048,576 (the file's declared max) | 206.16 GB | 215.85 GB | **no, 0.53x** |

## Falsifier 2: does NOT fire -- the experts are cleanly sliceable

Experts are the slowest-varying dimension of a fused 3-D tensor
(`ffn_gate_up_exps [4608, 4608, 384]`, `ffn_down_exps [2304, 4608, 384]`), so expert *i*
is one contiguous run. And the run is whole quant blocks: 21,233,664 and 10,616,832
elements per expert, exactly 82,944 and 41,472 blocks of 256, no remainder. A no-copy slice
is therefore legal without re-quantising a partial block -- which is the precondition the
GLM-5 machinery needs, now checked rather than assumed. Each tensor also lies wholly
within one shard, so one mmap window per shard suffices.

## Falsifier 3: FIRES -- see the table above

## Falsifier 4: FIRES, and it is where path (1)'s cost actually lives

The bytes are not the problem; the **operator set** is. `inkling2` carries structures GLM-5
does not, all small in bytes and each a new code path:

- `attn_sink_proj` (BF16, 48x) -- attention sinks;
- `attn_rel`, `attn_rel_bias`, `attn_rel_clip` with
  `relative_extent 1024`, `relative_length 16`, `relative_clip 8.0` -- a relative-position
  mechanism alongside RoPE;
- `attn_q_clip` with `qk_clip 22.627` and `log_scale_alpha 0.1`, `log_scale_floor 128000`;
- 4-wide convolutions on three paths: `attn_k_conv`, `attn_v_conv`, `attn_post_conv`,
  `ffn_post_conv` (dims `[4, 1024]` and `[4, 4608]`) -- short causal mixing across
  positions, which a decode loop must carry state for;
- `attn_res_query`, `ffn_res_query`, `output_res_query`;
- `exp_probs_b.bias` and `expert_weights_scale 8.0` in routing.

**And the blocks are not homogeneous.** 8 of the 48 differ structurally:
`attn_q_inp_norm`, `attn_k_inp_norm`, `attn_v_inp_norm`, `attn_k_conv_proj` and
`attn_v_conv_proj` exist in **8/48** blocks only; `attn_norm` in **40/48**;
`attn_res_query` in **47/48**. With `sliding_window 1024` declared, the 8 are almost
certainly the global-attention layers -- so the engine needs **two** block variants, not
one parameterised block. Nothing in the path (1) estimate accounted for that.

## The consequence that now matters more than memory

Path (1) is not memory-blocked. It is **bandwidth**-blocked, and the arithmetic follows
from numbers measured above rather than from any new assumption:

- a token touches **3.849 GB** of expert slices;
- the expert pool is **184.73 GB** and at most ~115 GB of it can be resident, so under
  uniform routing at best **62%** of those bytes are warm and **~1.45 GB per token** must
  come off the drive;
- to sustain the registered KPI of **6.49 tok/s** the drive must therefore deliver
  **~9.4 GB/s**, sustained, in 9.5-12.4 MB random slices.

That figure is an arithmetic consequence of measured quantities under one named
assumption -- uniform expert routing. It is **not** a measurement of the drive, and this
round does not claim one. If routing has strong locality, or reuse across tokens is high,
the requirement falls proportionally. **The next round measures the drive and the routing
distribution**, because if 9.4 GB/s is really needed, path (1) builds an engine that still
cannot reach the target, and that is worth knowing before 5,000 lines rather than after.
