# Round 15 prediction (written 2026-11-25 17:15Z, BEFORE measurement)

Policy: claude-opus-5.5. Cause (row 219): PIN_WINDOWS pins only the ~5.1 GiB of
non-expert windows; the 66 GB of routed-expert windows stay GPU soft-faulted, the
wired set churns (file-backed 73 -> 20 GB, flat pageins) and the prefill stalls
even with the page cache warm.

Edit: DS4_V41_PIN_EXPERTS=1 adds every routed-expert tensor window to the same
MTLResidencySet when the window is first built (v41_bridge.rs, routed wrap).

Protocol: one window, bench/v41_prewarm.py, then two single-slot served runs
(python3 bench/v41_slots.py --slots 1 --json --dry-run), trio + PIN_EXPERTS=1,
separate server starts.

Prediction:
- The pin log reaches ~70 GiB (5 + 66) without a residency error.
- Both runs complete; warm-up prefill < 400 s in BOTH runs (row 218 was 307 s once,
  row 219 stalled at 2055 s / never).
- Text byte-identical to the pinned reference for the 1019+128 fixture.
- If either run's prefill exceeds 400 s, GPU residency churn is not the (whole) cause.
