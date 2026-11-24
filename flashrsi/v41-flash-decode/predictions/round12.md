# Round 12 prediction (written 2026-11-24, BEFORE measurement)

Policy: claude-opus-5.5. Reader: python3 bench/v41_slots.py --slots 4 --json
--dry-run (pinned C4 protocol), serial worker, :8017/:8011 booted out
(user-approved), lease held.

Candidate (config): D = the trio (EXPERT_CACHE=0 MOE_SLAB=0 PIN_WINDOWS=1
DEVICE_ROUTE=1) + DS4_V41_MERGE=1 DS4_V41_PHASE_ATTN_OUT=1 DS4_V41_PHASE_ATTN_HEADS=1.

Cause (rows 210/211): the chain flags cut submissions 231 -> 119 a token and the
single-slot step to ~143 ms (0.80-0.86x of the trio).

Prediction:
- All four slots byte-identical to b3d28506bea89b19.
- C4 6.5-7.5 tok/s (trio runs 5.279 / 6.244, rows 208/209).
- If C4 < 6.2, the in-process step gain does not reach the served step.

## Rerun (written 2026-11-24 22:33, BEFORE measurement)

The first attempt (row 212) never finished its cold warm-up in 50 min: the
no-copy windows were GPU-faulted at ~0.78 GB/s. The rerun adds
DS4_V41_PREFAULT=1 (pread each window once at 7.3-7.9 GB/s before the GPU
sees it) to the same D config; no code change. Same predictions as above:
byte-identical, C4 6.5-7.5 tok/s. Additional: the warm-up completes inside
the 50 min cap; if it does not, PREFAULT is not the bottleneck of the cold path.
