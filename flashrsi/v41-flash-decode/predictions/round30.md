# Round 30: MERGE_MOE_CB clean re-measurement

## Cause
CB submission overhead in the per-slot MoE path under EXPERT_CACHE > 0.

Same mechanism as round 29 — reapplied on a clean machine (no llama-server
tenant). Round 29 was inconclusive due to memory pressure.

## Mechanism
Identical to round 29: merge 4 per-slot `encode_routed_moe` calls into ONE
command buffer per layer, using the existing `encode_routed_moe(cb, ...)`
API that accepts an external CB. Reduces routed_moe CBs from 160 to 40.
Same n_tokens=1 GPU kernels.

## Evidence from round 29
- 4-token correctness: SHA identical (65ee4e0cac83fc56)
- Cost census: CBs 592→472, routed_moe wall 781→676ms, GPU 95→76ms
- 128-token invalid due to memory pressure (control C4 2.608 vs baseline 8.908)

## Predicted
C4 up +1.5 (8.908 → ~10.4).

Same rationale as round 29: 120 fewer CB round-trips × 0.5-1.5ms each
saves 60-180ms. Step 445→325ms midpoint. Conservative: +1.0.

## Risk
Expert cache LRU divergence over 128 steps could make output non-identical.
If SHA differs, the round is inadmissible under the byte-identical protocol.
