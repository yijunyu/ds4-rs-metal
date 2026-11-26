# Round 18 prediction (written 2026-11-26 09:22Z, BEFORE measurement)

Policy: claude-opus-5.5. Diagnostic. Row 222: with no tenant and 40 GB free, the
served single-slot prefill still stalls; default-path code equals row 209's.

Protocol: one short window (~12 min). Prewarm, one single-slot served run (trio,
DS4_V41_COST=1), and during the prefill at ~4 and ~8 min: sudo powermetrics
gpu_power (GPU active residency, frequency), a 3 s process sample, vm_stat. Then stop.

Prediction (cause: per-command-buffer residency work on the unpinned no-copy expert
windows, not compute):
- GPU active residency during the stall < 30% (the GPU mostly idle) while the main
  thread is in waitUntilCompleted.
- If GPU active residency is > 70% at a normal frequency, the GPU is computing and the
  cause is compute or kernel-side faulting, not host-side residency bookkeeping.
