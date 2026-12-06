# Where prefill time actually is — measured 2026-12-06, round 34

The first measurement in this campaign taken **on the engine that serves this
model**, with an instrument that was **already in the tree** (`DS4_CHUNK_KPROF`
in `single_buffer_encoder.rs`, dumped by a `Drop` guard on every exit of
`prefill_chunk`). No code change.

| stage | wall | share | dispatches |
|---|---|---|---|
| **`4_ffn_moe`** | **277.20 s** | **96.5%** | 1330 |
| `3_output_proj` | 5.12 s | 1.8% | 129 |
| `1_attn_half` | 3.15 s | 1.1% | 430 |
| `2_attn_core` | 1.06 s | 0.4% | 211 |
| `2c_idxsetup` | 0.57 s | 0.2% | 588 |
| `2b_flash_batched` | 0.027 s | 0.0% | 21 |
| `2c_score` | 0.007 s | 0.0% | 21 |
| `0_phaseA` | 0.004 s | 0.0% | **0** |
| `2c_topk` | 0.0003 s | 0.0% | 21 |
| **total** | **287.1 s** | | **2751** |

## What this kills

- **Attention is 1.7% in total.** The "sequential attention inside a chunk"
  lever named one round earlier does not exist.
- **The indexer is 0.2%.** V4-Flash's sparse-attention selector is not a cost.
- **`0_phaseA` is 0.0% with zero dispatches**, so `DS4_CHUNK_PHASE_A_BATCH` is
  genuinely defaulted on — that source comment was accurate.
- Every lever rounds 24-33 reached for lives inside the one stage nobody had
  sized.

## What it does NOT establish

That 96.5% is reducible. A stage can be large and irreducible, and this one holds
**both** the expert reads and the expert matmuls. For a 1019-token prompt against
148.77 GB of expert tensors, part of that share is the model, not the engine.

What it does settle is **where the contested I/O question lives**: expert I/O and
expert compute are inside this single stage. That is why rounds 24-33's I/O
experiments were moving a part of 96.5% with no way to separate it from the
compute beside it — neither null nor attributable. **Separating them needs its
own instrument, not another I/O flag.**

## Two corrections this measurement forced

**The prompt is prefilled in SEGMENTS, not one chunk.** The entry lines read
`k_positions=199 start=0` and later `k_positions=1018 start=0`. My reading of the
`auto_chunk` conditions gave a single chunk of K=1018; that was incomplete,
because the caller above `prefill()` feeds the prompt in pieces. **Per-token
figures such as "315 ms a token" must be recomputed against the real
segmentation.**

**The KPI band is still unmeasured in the current regime.** 257.3 / 218.5 / 237.3
spread far wider than the ±2.2% this campaign has been using to void rounds.

---

## Final figures for the whole run, and two corrections

The table above was read mid-run. At the run's end, across **both** requests and
the 128 decode steps:

| | |
|---|---|
| cumulative total | **875.54 s** |
| dispatches | **16,236** |
| **`4_ffn_moe`** | **839.77 s = 95.9%**, 8,376 dispatches |

So the share holds at ~96% over the whole run, which means **decode is
MoE-dominated too**, not just prefill.

### Correction 1: the "prefilled in SEGMENTS" claim above was overreach

The only `entry` lines are `k_positions=199 start=0` and `k_positions=1018
start=0` — **both `start=0`**. That is two requests, each prefilling in ONE
chunk, not one prompt fed in pieces. The evidence supports "two calls of
different length" and nothing more. My reading of the `auto_chunk` conditions
(one chunk, K=1018) was right for the 1019-token request after all, and the
correction I wrote against it is withdrawn.

### Correction 2: the KPI reached its target, and that means less than it sounds

`kpi=261.2` against `target_value = 261.0`. But that target was **reset by me in
round 28**, from 324 down to the measured family mean, when I judged the campaign
device-bound. **Hitting it means performing at the baseline, not beating it.** No
speed has been produced; what the campaign has produced is knowledge, including
the correction of several of its own conclusions.

Stated plainly so a later reader does not mistake a re-based target for a win.

### And this round argues against instrument cost once more

Round 34 carried `DS4_CHUNK_KPROF=1` and returned the **best** KPI of the last
four (261.2 against 257.3 / 218.5 / 237.3). The spread is environmental.
