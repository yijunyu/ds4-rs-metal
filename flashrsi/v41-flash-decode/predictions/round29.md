# Round 29: MERGE_MOE_CB — merge per-slot routed MoE CBs into one per layer

## Cause
CB submission overhead in the per-slot MoE path under EXPERT_CACHE > 0.

Same root cause as rounds 27-28, but a DIFFERENT mechanism: instead of using
the fundamentally slower `routed_moe_ids_batch` (n_tokens>1 kernel), merge
4 single-token `encode_routed_moe` calls into ONE command buffer per layer.

## Evidence from cost census (4-token batched, warm step)

| site | n | wall_ms | gpu_ms | dispatches |
|------|---|---------|--------|------------|
| routed_moe | 160 | 781 | 95.5 | 320 |
| (all sites) | — | ~1393 | 329 | 7408 |

routed_moe: 160 CBs, 4.88 ms/CB wall, but only 0.60 ms/CB GPU.
Host overhead: 686 ms (88%) for 160 CB create + commit + wait cycles.

## Mechanism

The bridge already separates `encode_routed_moe(cb, ...)` from CB lifecycle.
It encodes pair_swiglu + sum6 (2 dispatches, n_tokens=1) into a caller-provided
CB and returns `RoutedMoeBuffers` for later readback.

Current (Phase B per layer):
  for slot in 0..4:
    cb = bridge.command_buffer_at("routed_moe")
    bufs = bridge.encode_routed_moe(cb, slot_params)   // 2 dispatches
    cb.commit(); cb.wait()                              // 1 CB round-trip
    readback(bufs)                                      // host copy

Proposed (Phase B per layer):
  cb = bridge.command_buffer_at("routed_moe")
  for slot in 0..4:
    bufs[slot] = bridge.encode_routed_moe(cb, slot_params)  // 2 dispatches
  cb.commit(); cb.wait()                                     // 1 CB round-trip
  for slot in 0..4:
    readback(bufs[slot])                                     // host copy

This reduces routed_moe from 160 CBs to 40 CBs (one per layer). The GPU
kernels are IDENTICAL (same pair_swiglu + sum6, same n_tokens=1). Each merged
CB has 8 dispatches (4 × 2) instead of 2.

## Expert cache compatibility

Each `encode_routed_moe` call looks up 6 expert IDs in the layer's 96-slot
cache. For 4 slots that's up to 24 unique experts; 96 >> 24. The lookups
happen sequentially on the host before the CB encodes, so no race condition.
Cache eviction order changes are benign because the cache has ample capacity.

## Predicted
C4 up +1.5 (8.908 → ~10.4).

Rationale: 120 fewer CB round-trips. Round 24: 236 CBs, 445ms step, 273ms GPU,
172ms host overhead → 0.73 ms/CB average. MoE CBs are small (2 dispatches) so
per-CB overhead is at least 0.5 ms. Conservative: 120 × 0.5 = 60 ms savings.
Optimistic: 120 × 1.5 = 180 ms. Midpoint: ~120 ms.
Step 445 → ~325ms. C4 = 8.908 × (445/325) ≈ 12.2.
Conservative bound: +1.0 (savings only 60ms).

## Risk
1. The bridge's `encode_routed_moe` may hold state that conflicts when called
   4 times into the same CB (buffer pool reuse, counter tracking). Mitigation:
   each call allocates its own output buffers.
2. Expert cache miss copies are host-side and block the encode. With 4 slots'
   experts looked up at once, the miss window may widen. Mitigation: cache has
   96 slots, only 24 needed; misses are rare in warm state.
3. `RoutedMoeBuffers` holds Metal buffer references. 4 live buffer sets per
   layer means 4× transient Metal buffer pressure. At out_dim=5120, each set
   is ~80 KiB, 4× = 320 KiB. Negligible.

## Implementation notes
- Need to expose `command_buffer_at` and `wait_and_charge_gpu` as callable
  from v41_step.rs, or add a new bridge method `routed_moe_ids_merged`.
- v41_step.rs Phase B per-layer loop needs restructuring: collect all slots'
  router results first, then do merged MoE, then per-slot pending_tail.
- Byte-identical output: same kernels at n_tokens=1, same expert cache state.
  Should be guaranteed. Verify with single-step comparison before full benchmark.
