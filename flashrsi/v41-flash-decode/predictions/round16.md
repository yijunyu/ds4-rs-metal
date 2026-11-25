# Round 16 prediction (written 2026-11-25 19:15Z, BEFORE measurement)

Policy: claude-opus-5.5. Diagnostic round. Rows 218-220: the served single/four-slot
prefill took 307 s once, then stalled (2055 s / never) or, with all expert windows
pinned, 1174 s and a failed command buffer. Row 219 saw ~35 GB of anonymous memory
beside the 72 GB working set on a 128 GB box.

Cause under test: memory pressure, not GPU residency alone -- the server's own
anonymous footprint plus the 72 GB file-backed working set exceed what the box keeps
resident, so expert pages are evicted and re-faulted during the prefill.

Protocol: one window; bench/v41_prewarm.py; two single-slot served runs, trio (no
PIN_EXPERTS), separate server starts; an external 20 s sampler logs ds4-server RSS
and phys footprint (top), vm_stat free/wired/file-backed/anonymous/pageins, and one
vmmap --summary per run. The new cb_error_text names the error of any failed
command buffer.

Prediction:
- ds4-server phys footprint >= 25 GB during the prefill (the 35 GB anon is ours).
- A run whose prefill exceeds 600 s shows file-backed pages falling below ~50 GB
  while pageins rise; a run under 400 s keeps file-backed above ~65 GB.
- If footprint stays < 10 GB and file-backed stays high in a stalled run, memory
  pressure is refuted and the stall is GPU-side.
