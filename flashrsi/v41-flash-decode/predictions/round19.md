# Round 19 prediction (written 2026-11-26 09:38Z, BEFORE measurement)

Policy: claude-opus-5.5. Row 223: routed MoE costs ~85-92 ms wall a layer for ~1.1 ms
of GPU work on the trio's whole-tensor no-copy expert windows; the GPU is 78% idle.

Two 4-minute single-slot served arms, read from the per-step DS4_V41_COST lines during
the prefill (no full prefill needed):
- A: the expert-cache path (DS4_V41_PIN_WINDOWS=1 only; EXPERT_CACHE default 72 slots,
  MOE_SLAB default on, no DEVICE_ROUTE): selected experts are copied into GPU-owned
  buffers, so no no-copy expert window is bound.
- B: trio + DS4_V41_PIN_EXPERTS=1, with cb_error_text naming any failure.

Prediction:
- A: routed_moe wall <= 15 ms a layer (<= 600 ms a step of 40 layers), prefill pace
  <= 0.5 s a position.
- B: either the command buffer fails and the NSError names an out-of-memory or
  residency error, or routed_moe wall falls to <= 10 ms a layer.
