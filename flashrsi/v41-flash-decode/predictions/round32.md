# Round 32: MERGE_TAIL_CB — fold moe_tail into the merged routed_moe CB

## Cause
Per-layer moe_tail CB submission overhead: 40 CBs, 17ms host, 1ms GPU.

## Evidence
Round 31 warm cost census (step 524ms, cbs=332):
  shexp:         40 CB, wall=31ms, gpu=14ms, host=17ms
  moe_tail:      40 CB, wall=18ms, gpu= 1ms, host=16ms
  routed_moe:    40 CB, wall=110ms, gpu=85ms, host=25ms (already merged 4→1/layer)

shexp and routed_moe are independent (both read ffn_norm). moe_tail depends on
their outputs (routed + shared → block), currently computed on the host after
readback.

## Mechanism
The pending_tail path (v41_step.rs line 3128-3186) collects each slot's
`routed.out + shared` block on the host, stacks them, and calls
`round_then_expand_n` in its own CB. This host add + separate CB is what the
cost census shows as moe_tail's 40 CBs with 16ms host overhead.

If the routed MoE's merged CB also encodes the tail (round + HC expand), the
host add disappears and moe_tail's CB becomes zero.

Approach: extend `routed_moe_ids_merged` to also encode the tail kernels (bf16
round + hc_expand) into the same CB, reading routed + shared outputs from GPU
buffers directly. The readback then returns the final residual instead of the
intermediate routed output.

This is equivalent to `RoutedMoe.tail` being `Some(...)` on the merged path —
the same mechanism that chain_b uses.

## Predicted
shexp: 40 → 0 CBs (folded into routed_moe via MoeTail.shexp).
moe_tail: 40 → 0 CBs (folded into routed_moe via MoeTail.tail).
Total CBs: 332 → 252 (-80).
Host savings: 80 × 0.4ms (per-CB overhead) + 33ms (shexp+moe_tail host) ≈ 65ms.
4-slot step: 524ms → ~459ms.
1-slot step: 269ms → ~204ms.
C4 (4-slot): 7.63 × (524/459) ≈ 8.7.
C4 (1-slot): 3.71 × (269/204) ≈ 4.9.
Byte-identical b3d28506bea89b19 / 3ceb315f497c489b.

## Risk
1. The merged routed_moe CB becomes heavier (more GPU work per CB). The GPU may
   pipeline stall if the tail kernels' memory traffic contends with routed_moe's.
   Mitigation: the tail is tiny (bf16 round + expand over n_embd × 4 tokens).
2. Shared expert output must be on GPU when the tail reads it. Currently
   shared_expert_n returns to host. Would need a device-side variant or to encode
   shexp into the same CB.
   Mitigation: start with just tail, add shexp merge later if device buffers exist.
