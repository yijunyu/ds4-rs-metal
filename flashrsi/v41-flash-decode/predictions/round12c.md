# Round 12c diagnostic prediction (written 2026-11-24 23:25, BEFORE measurement)

Two four-slot C4 runs with D (row 212 and the PREFAULT rerun) both stopped
logging at "pinned 5.1 GiB of weight windows resident" for 50 min, while the
single-slot D runs (rows 210/211) completed. PREFAULT=1 did not move the stall
point, so the GPU page-fault rate is not the cause.

Diagnostic (no code change): the same four-slot D server, sampled every minute
for <= 18 min (ds4-server CPU and RSS, vm_stat pageouts/swapouts, memory_pressure,
log tail), plus a 'sample' of the process at ~6 and ~12 min.

Hypotheses and what each predicts:
- H1 memory thrash (per-slot buffers sized by ctx=262144 x 4 slots under the
  chain flags): swapouts climb, free memory near zero, CPU mostly in kernel/VM.
- H2 deadlock/hang: CPU near 0, the stack parked in a wait (command-buffer
  waitUntilCompleted, a mutex or a condvar) and unchanged between samples.
- H3 just slow (cold reads): CPU and disk reads active, pinned count advancing.
Prediction: H1 (most likely), else H2.
