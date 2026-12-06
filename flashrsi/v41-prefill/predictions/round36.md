# v41-prefill round 36 -- prediction (written before measuring, 2026-12-06)

What are the 591.68 host-seconds doing? First question: **does the K-batched
chunk still have expert sparsity at all?**

## Why this question, and why this instrument

Round 35 measured `4_ffn_moe` at 594.97 s wall, 3.29 s GPU, **591.68 s host** --
99.4% host, against `3_output_proj`'s 47.8% GPU in the same run as a control.

`DS4_MOE_EXPERT_PROFILE`, already inside `encode_ffn_chain_k`, reports per layer:

    MOEEXP layer= K= slots= distinct= blowup=     (blowup = distinct/6)

This is the **eighth** existing instrument this campaign has found behind a
`DS4_*` flag (after `DS4_SLAB_NOCACHE`, `DS4_V41_COST`, `DS4_CHUNK_KPROF`,
`commit_wait_gpu_us`, `DS4_LAYER_PROF`, `DS4_KERNEL_PROFILE_FINE`,
`DS4_LAYER_PROFILE`). **I have not once needed to write an instrument; I have
needed to search for flags.** Every one I wrote myself cost a round.

## The design property that matters here

**The metric is a COUNT, not a time.** How many distinct experts a chunk selects
does not depend on timing, on where a `commit_wait` sits, or on how warm the page
cache is. This campaign has lost rounds to instrument cost (29, 30, 32) and to a
17% environmental KPI spread; **this round's metric is immune to both by
construction.**

For the same reason I am NOT also enabling `DS4_LAYER_PROF` as a control in this
round. It would change two things at once and leave neither clean.

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: `distinct` experts per layer for the K=1018 chunk, as a fraction of
  `n_expert = 256`. magnitude **0.98**, band 0.85-1.00.
- basis: 1018 positions x top-6 = 6108 selections drawn over 256 experts. Even
  under a strongly skewed router, coupon-collector arithmetic makes near-complete
  coverage overwhelmingly likely. If so, `blowup` is about **42.7x** and the
  K-batched chunk has **no sparsity left**: a layer must touch all 3.46 GB of its
  experts instead of a token's 81 MB.
- the mechanism this would give, stated as a consequence and not as a finding:
  43 layers x 256 experts = 11,008 expert activations, and 591.68 s / 11,008 =
  **53.7 ms of host time per expert**. That is the number the next round would
  have to attack, and attacking it is NOT this round's claim.
- falsifiers, meanings fixed now:
  - **`distinct`/256 below 0.50**: sparsity survives K-batching, the blowup story
    is wrong, and the host cost is something else entirely -- most likely per-slot
    rather than per-expert work, which points at the `for kk in 0..k_positions`
    loops in `encode_ffn_chain_k` instead.
  - **`distinct` scaling with K across the 199-position and 1018-position
    chunks**: then the cost is a property of chunk SIZE and the lever is chunk
    size, which is already a knob (`DS4_PREFILL_CHUNK`) rather than new code. The
    199-chunk gives this comparison for free in the same run.
  - `blowup` near 1.0: the router is collapsing onto a handful of experts, which
    would be a correctness alarm, not a performance finding, and takes priority
    over this campaign.
- not claimed: that full expert coverage is avoidable. A prompt of 1018 tokens
  may genuinely need every expert, in which case the bytes are irreducible and
  only the **per-expert host cost** is addressable. Those are different levers and
  this round separates neither -- it only establishes whether sparsity exists.
