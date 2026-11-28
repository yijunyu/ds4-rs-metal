# Round 27 prediction — BATCH_ROUTED_MOE

## Cause

Per-slot routed MoE submission overhead: in the batched walk's Phase B
Pass 2, each slot opens its own command buffer for `routed_moe_ids`
(commit + wait + read-back). With 4 slots, that is 4 CB submissions per
layer × 40 layers = 160 CB round-trips whose GPU work could share one
buffer.

## Root cause (SIM)

CB submission overhead in the per-slot MoE path under EXPERT_CACHE > 0.

## Action

Add `DS4_V41_BATCH_ROUTED_MOE=1` to v41_step.rs. When set, Phase B
Pass 2 collects all slots' router selections and ffn_norm vectors, then
calls `routed_moe_ids_batch` once per layer instead of `routed_moe_ids`
once per slot.

`routed_moe_ids_batch` already exists (v41_bridge.rs:12026) and is
compatible with EXPERT_CACHE because `encode_routed_moe_core` iterates
the flat `selected` array through `pool.slot_for` regardless of
n_tokens.

Shared expert (`shared_expert_n`) is already batched at line 2986 and
is unaffected. The tail (pending_tail) is already deferred at line 3087
and is unaffected.

## Predicted outcome

- metric: C4
- direction: up
- magnitude: +0.8  (8.908 → ~9.7)
- rationale: 160 CB submissions → 40 saves ~120 × 0.5 ms host overhead
  = 60 ms per step. 4-slot step drops from ~449 ms to ~389 ms. C4 ≈
  4 / 0.389 ≈ 10.3, conservatively +0.8 to account for cache-miss
  variance.

Written before measurement: 2026-11-28.
