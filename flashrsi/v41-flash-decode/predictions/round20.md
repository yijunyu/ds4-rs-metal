# Round 20 prediction (written 2026-11-26 16:47Z, BEFORE measurement)

Policy: claude-opus-5.5. Row 224: DS4_V41_PIN_EXPERTS=1 cut the routed-MoE stall from
85 to ~10 ms a layer; the remaining per-step wall is ~0.9 s for ~0.15 s of GPU, spread
over 226 command buffers a step (D has 119).

Protocol: host just rebooted (up 10 min, 111 GB free, no tenant, :8017/:8011 not
running). One window: bench/v41_prewarm.py, then the pinned four-slot C4
(python3 bench/v41_slots.py --slots 4 --json --dry-run, row 209 protocol), with
D + PIN_EXPERTS=1 (trio + MERGE + PHASE_ATTN_OUT + PHASE_ATTN_HEADS + PIN_EXPERTS).
50-minute cap.

Prediction:
- The warm-up prefill finishes in < 900 s (~0.6-0.9 s a position).
- C4 byte-identical (b3d28506bea89b19) and >= 6.244 (row 209), in the range 6.5-8.5:
  pinned experts remove the MoE wait, and D's submission count halves the
  per-buffer latency that is left.
- If C4 < 6.244, the per-buffer latency is not what bounds the served four-slot step.
