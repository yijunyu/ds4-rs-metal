# Round 10 prediction (written 2026-11-24, BEFORE measurement)

Policy: claude-opus-5.5. Reader: python3 bench/v41_slots.py --slots 4 --json
--dry-run (the pinned C4 protocol: 1019+128, ctx 262144, warm-up discarded,
union-of-windows aggregate), :8017/:8011 booted out (user-approved), lease held.

Candidate (config, served): the round 9 trio -- DS4_V41_EXPERT_CACHE=0
DS4_V41_MOE_SLAB=0 DS4_V41_PIN_WINDOWS=1 DS4_V41_DEVICE_ROUTE=1 -- against the
default (expert cache 96), serial worker in both arms (no serve batching).

Cause: the served step pays host round trips between the router and the routed
MoE (row 207: -80 submissions, 0.907x step in-process).

Prediction:
- All four slots byte-identical to b3d28506bea89b19 in both arms.
- Base C4 4.3-4.7 (rows 197/198/204).
- Trio C4 4.9-5.6 tok/s (base / 0.85-0.91), i.e. +8-20%.
- If C4 moves < 4%, the in-process gain does not reach the served step.
Order: trio first, then base, in one window (the base is the better-known arm).
