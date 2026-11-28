# Round 28: BATCH_ROUTED_MOE (fix round 27 implementation bugs)

## Cause
CB submission overhead in the per-slot MoE path under EXPERT_CACHE > 0.

Same cause as round 27 — the prediction was correct (160 CB → 40 saves
submissions) but the implementation had two correctness bugs.

## Round 27 post-mortem

Bug 1: `tail = None` passed to `routed_moe_ids_batch` — the MoE block's
BF16 round + HC expand + residual addition were skipped, producing wrong
output at every layer.

Bug 2: batch `RoutedMoe` constructed with `gate/up/mid = Vec::new()`,
`tail = None`, `shared = None` — the per-slot fallback `unwrap_or`
only covered `shared`, not `tail`. The tail's `(moe_block, residual)`
pair is load-bearing: without it, the layer writes the raw MoE sum
directly to x, which is a completely different value.

Result: output not byte-identical (4 different SHA256s), step 4983ms
(11x baseline), C4 0.796 (91% regression).

## Action for round 28

Fix both bugs:
1. Pass the correct `tail` parameter to `routed_moe_ids_batch` — but
   since `MoeTail` references per-slot buffers (the residual for one
   token), we must either:
   (a) Call without tail and do tail processing per-slot on the host
       from the batch output, or
   (b) Build a batched MoeTail that stacks all slots' residuals.

   Option (a) is simpler: the tail kernel fuses BF16 round + HC expand
   but these are small ops (d-dimensional). The savings come from
   collapsing 4 × 11 MoE dispatches into 1 × 11 dispatches.

2. Split `routed.out` correctly and also handle `routed.tail` and
   `routed.shared` from the batch output when they are present.

3. Guard: verify byte-identical output with the per-slot path before
   measuring C4.

## Predicted
C4 up +0.8 (8.908 → ~9.7).

Rationale: 120 fewer CB submissions (160 → 40 MoE), each at ~0.5ms
host overhead, saves ~60ms/step. Step 445 → ~385ms. C4 = 4 × 128 /
(4 × 385/128) = ~10.6? No: C4 = sum(gen-1) / union(windows). With
step ~385ms, decode window ~128 × 385/128 = ~385... that's wrong.
Better: round 24 had decode_windows ~17.4s for 128 tokens → 7.35ms/tok.
If step drops proportionally from 445 to 385, that's -13.5%, so
C4 from 8.908 → ~8.908 / 0.865 → ~10.3. Conservative: +0.8 to +1.4.

## Risk
The batch MoE output may still produce non-identical results if the
expert cache's slot assignment order differs between batch (24 experts
at once) and sequential (6+6+6+6 experts). The LRU eviction order
changes when 24 experts compete at once vs. 6 at a time. This would
make the measurement inadmissible.

Mitigation: run a single-step comparison (batch vs. per-slot) before
the full benchmark. If not byte-identical, the round is recorded as
inconclusive and the cause needs "expert cache determinism under
batching" investigated first.
