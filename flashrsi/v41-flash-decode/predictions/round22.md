# Round 22 prediction (written 2026-11-26 17:44Z, BEFORE measurement)

Policy: claude-opus-5.5. Diagnostic. Row 226: the four-slot shared decode step costs
666 ms, 4.75x the 140 ms single-stream step. New: the batch path adopts the
DS4_V41_PREFIX_DISK snapshot (exact full-prompt match only), so the arms skip the
per-position prefill; byte identity is still checked.

Protocol: one window; D + PIN_EXPERTS + DS4_V41_COST=1 + PREFIX_CACHE=1 + PREFIX_DISK;
arm 1 single slot, arm 2 four slots with SERVE_BATCH=1. Compare the per-site
gpu_ms and wall ms of a decode step.

Prediction (cause: per-slot weight reads, the kernels do not share weights across slots):
- Batched routed_moe and attn_project gpu_ms ~4x single (within 3-5x), and the
  batched step's total gpu_ms >= 3x single; wall/gpu ratio similar in both.
- Text byte-identical b3d28506bea89b19 with the adopted snapshot.
