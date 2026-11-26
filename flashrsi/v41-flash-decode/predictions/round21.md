# Round 21 prediction (written 2026-11-26 17:14Z, BEFORE measurement)

Policy: claude-opus-5.5. Row 225: with D + PIN_EXPERTS the served path is reproducible
(prefill 144 s) but the serial worker caps C4 at one stream's step (5.868). Row 204's
served batching (DS4_V41_SERVE_BATCH=1) regressed 4.45 -> 3.82 under the old
expert-window stall, which no longer applies.

Protocol: same window recipe; pinned C4 with D + PIN_EXPERTS + DS4_V41_SERVE_BATCH=1.

Prediction:
- Byte-identical b3d28506bea89b19 across the four slots.
- Decode windows overlap; C4 >= 8.0 (four streams sharing each layer's weights in one
  batched step at <= 2x the single-stream step).
- If C4 < 6.244, batched serving is still bound by per-slot submissions and the next
  lever is expert-grouped MoE (direction B).
