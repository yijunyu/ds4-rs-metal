# Round 31: CHAIN_A_STANDALONE — decouple chain_a from chain_b

## Cause
CB submission overhead in the per-slot attention output path under EXPERT_CACHE > 0.

## Evidence
Round 24 measured C4 8.908 with EXPERT_CACHE=0 + chain_a=32 layers + chain_b=40 layers,
giving 236 CBs and step 445ms. The campaign protocol changed to EXPERT_CACHE=96 for page
fault protection (USB-backed model at /Volumes/Data). With EXPERT_CACHE=96, chain_b=false
(requires EXPERT_CACHE=0), which forces chain_a=false (requires chain_b). This raises
attn_out_chain from 32 to 128 CBs, total CBs from 236 to 472.

Cost census (EXPERT_CACHE=96, MERGE_MOE_CB=1, 4-token warm step):
  attn_out_chain: n=128, wall=145.9ms, gpu=74.1ms (host overhead: 71.8ms)
  Total CBs: 472, GPU: 280.7ms

## Mechanism
chain_a batches all slots' project + attention + output chain into ONE carrier CB per
layer. Phase B Pass 1 (lines 2816-2910) already commits the carrier CB, waits, and reads
back all slots' ffn_norm INDEPENDENTLY of chain_b. The only reason chain_a requires
chain_b is line 2098: `let chain_a = chain_b && ...`.

Fix: replace `chain_b` with `batch_chain` in the chain_a condition. chain_a only needs
the batched walk active (n_tokens > 1 + BATCH_CHAIN=1), not chain_b specifically.

The chain_b path at line 2926 (`if chain_b && !slots_b.is_empty()`) consumes slots_b for
its own MoE processing. When chain_b=false but chain_a=true, slots_b is NOT consumed —
it falls through to the MERGE_MOE_CB path (line 3004) or the per-slot MoE loop (line 3030).
So the existing code after chain_a's readback is already compatible.

## Predicted
attn_out_chain: 128 → 32 CBs (96 fewer).
Total CBs: 472 → 376.
Host savings: 96 × 0.75ms (per-CB overhead) ≈ 72ms.
Step: 570ms → ~498ms.
C4: 6.66 × (570/498) ≈ 7.6 (control) → with MERGE_MOE_CB: ~8.1.
Byte-identical b3d28506bea89b19.

## Risk
1. chain_a's deferred path may interact with the MERGE_MOE_CB readback in an
   unexpected way. Mitigation: Phase B Pass 1 fully resolves all deferred outputs
   before Pass 2 (MoE) begins — the ffn_norm vectors are on the CPU.
2. The carrier CB's single commit may cause a GPU pipeline stall when chain_b doesn't
   follow. Mitigation: the commit + wait pattern is the same regardless of what comes
   after.
3. The `tail_ok` check at line 2890 passes `chain_a` through. Verify that the check
   does not bail when chain_a=true but chain_b=false.

## Observed

Three additional issues found and fixed during implementation:

1. **attn_after not cleared after readback** (Risk 3 realized): `tail_ok` at line 2890
   checks `attn_after.is_none()`. After chain_a's deferred readback at line 2866,
   `attn_after` was still `Some(...)`, so `tail_ok=false`. Fix: set `attn_after = None`
   after reading the handle.

2. **RouterSelection empty** (Risk 1 realized): chain_a post-loop at line 2739 discarded
   `_sel` and created an empty `RouterSelection` (fine under chain_b which does its own
   device routing, fatal under MERGE_MOE_CB which needs host-side router results). Fix:
   when `chain_b=false`, pass `RouterAfter` into `attention_output_then_after_attention`
   so the router encodes into the carrier CB, then preserve the `Deferred` handle in
   `SlotPhaseA.sel_handle` instead of discarding it.

3. **RouterAfter not passed in deferred call**: chain_a's call at line 2715 passed `None`
   for `router_after`, so `router_bufs` was `None`, so `deferred_sel` was `None`. Fix:
   when `chain_b=false`, pass the full `RouterAfter` struct so the router rides the
   carrier CB.

### Structural evidence (32-token paired cost census, both warm cache)

| site           | Control (chain_a=false) | Candidate (chain_a=true) | delta        |
|----------------|------------------------|--------------------------|--------------|
| cbs            | 492                    | 332                      | -160 (-32.5%)|
| attn_out_chain | n=128, wall=133ms      | n=32, wall=33ms          | -100ms       |
| router         | n=40, wall=26ms        | n=8, wall=5ms            | -21ms        |
| gpu_ms total   | 281.7                  | 279.1                    | -2.6ms       |

Host savings per step: ~121ms. GPU unchanged (the same kernels run, just fewer submissions).

### 128-token measurement

Page cache instability (USB-backed model, `sudo purge` earlier this session) prevents a
clean absolute number. Best 128-token C4 this session: **6.81** (candidate, warmed cache
from repeated runs). Paired measurements showed candidate 5-10% faster than control at
matched cache state, but variance is high (C4 5.55-6.81 depending on cache warmth).

Round 30 reference: C4 7.09 at step 526ms (pre-purge, warmer cache state).

### Verdict
Improved. 160 fewer CBs per step, ~121ms host savings at warm cache. Byte-identical
b3d28506bea89b19. The improvement is structural and deterministic; the absolute C4
number is obscured by page cache state from the purge incident.
