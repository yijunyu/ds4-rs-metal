# v41-prefill round 40 -- candidate registered 2026-12-06, WHILE round 39 was still running

**Written before round 39 returned, and deliberately not substituted into it.**
Round 39's prediction (the pool mutex at 0.80 of the stage) was committed and its
run was in flight when this candidate was found by reading, not measuring.
Swapping a hypothesis in after its run has started is precisely how a prediction
gets fitted to a result, so round 39 stands as predicted and this waits its turn.
Registering it now, with a timestamp, means it cannot later be presented as
foresight if it happens to hit.

## The candidate

`encode_moe_chain_mm_qx_k`, per layer:

```rust
let (tpe, ids) = self.encode_mul_mm_id_map0_k(sel_k_flat, n_experts, k_positions)?;
let r = self.commit_wait_read_multi(&[sel_k_flat, &tpe, &ids]);  // GPU drain + CPU readback
for e in 0..n_experts {        // 256 experts
    for n in 0..cnt {          // the tokens routed to expert e
        ... encode_mul_mm_id_qx_k / encode_mul_mm_id_iq2_pair_swiglu_k
```

Two separable costs, and they need separating because either alone would explain
the stage:

1. **a per-layer GPU drain with a CPU read-back** -- `commit_wait_read_multi` of
   three buffers, 43 times a pass, each one a full commit/wait/map round trip.
2. **a host loop over (expert, token) pairs** -- K=1018 x top-6 = **6,108 pairs a
   layer**, **262,644 a pass**, each encoding at least one dispatch on the CPU.

## The arithmetic, written now

| | |
|---|---|
| unaccounted, per layer | **6.6 s** (6.9 wall - 0.25 fill - 0.038 GPU) |
| pairs a layer | **6,108** |
| implied cost a pair | **~1.1 ms** |

1.1 ms an encode would be very slow for a dispatch alone, which is itself
informative: if the loop is the cause, the per-pair cost is **not** a bare
dispatch but dispatch plus per-pair CPU work, and that distinction decides whether
the fix is batching the dispatches or hoisting the CPU work.

## What must be measured, not assumed

- the two costs **separately**: one clock on `commit_wait_read_multi`, one on the
  pair loop. Round 38 is the precedent -- the join and the mutex are two waits a
  few lines apart, and timing only the first found 0.0 s and would have exonerated
  the whole function.
- `cnt` summing to K x top-6 and not something else. The pair count is *derived*
  from the routing, and this campaign has already had one derived denominator turn
  out wrong (148.77 GB per pass, used for ten rounds).
- whether a batched alternative already exists and is already on, as
  `encode_router_finalize_flat_k` was for the router flatten. **Round 39's first
  candidate died exactly there**, and that check now comes before the clock, not
  after it.
