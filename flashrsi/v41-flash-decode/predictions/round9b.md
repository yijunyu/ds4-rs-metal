# Round 9 step 2 prediction (written 2026-11-24, BEFORE measurement)

Policy: claude-opus-5.5. Single slot, bench/v41_slots.py --slots 1 --tokens 32
--no-warmup, pinned 1019-token prompt; DS4_V41_COST=1 for per-token submissions.

Candidate (tool/wiring): DS4_V41_DEVICE_ROUTE=1 on the pinned no-copy expert arm
(B = DS4_V41_EXPERT_CACHE=0 DS4_V41_MOE_SLAB=0 DS4_V41_PIN_WINDOWS=1):
router_then_routed_moe encodes the router logits matvec, the selection and the
routed MoE (+ chained tail) into ONE command buffer, the MoE reading ids and
weights from the router's device buffers -- the event-tensor step's first link.

Cause: per layer the walk pays three submissions and waits for logits, router and
MoE because the MoE's encode needed the selection on the host.

Prediction (C = B + DEVICE_ROUTE vs B, same window, order B/C/C/B):
- Text identical to A/B (3ceb315f497c489b).
- Submissions per token down by ~80 (2 per layer x 40).
- Decode step down 8-20% (row 201: ~0.3-0.5 ms a submission+wait; 80 of them is
  ~25-40 ms of a ~200-340 ms step).
- If the step moves < 3%, submissions are not where the host time goes.
