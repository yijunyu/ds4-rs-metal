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

## Rerun 2 (written 2026-11-24 23:57, BEFORE measurement)

Cause found (row 213): the per-position prefill on a cold page cache, not the
step. New serving feature DS4_V41_PREFIX_DISK (with DS4_V41_PREFIX_CACHE=1): a
full-prompt V41PrefillSnapshot saved to /Volumes/Data/coder/v41-prefix by one
single-slot run (23:48-23:56, prefill 469 s, 28 MB) is loaded by the fresh
server, so the warm-up and the four slots adopt the prefix instead of
prefilling. The KPI counts decode windows only, so this does not change what
C4 measures. Predictions: all four slots byte-identical to b3d28506bea89b19
(the snapshot round trip is exact); C4 6.5-7.5 tok/s; the run finishes in
< 15 min.

## Rerun 3 (written 2026-11-25, BEFORE measurement)

Row 214: the disk snapshot removes the prefill, but decode is fault-bound on a
cold page cache (one step 419 s, CPU idle). Rerun 3 adds a warm step inside the
window, before the server starts: sequential cat of shard 6 (103 GB) then
shards 1-5 (67 GB), so the non-expert tensors and part of the experts are
resident. Predictions: the cat runs at >= 5 GB/s (< 35 min); C4 6.5-7.5 tok/s;
four slots byte-identical to b3d28506bea89b19. If the first slot still stalls,
the ~110 GB of cache cannot hold the decode's hot set and the protocol needs
a smaller footprint (expert-cache slab) rather than warming.

## Rerun 4 (written 2026-11-25 11:08Z, BEFORE measurement)

Round 12d (row 216): with the disk snapshot every step after an adopt runs at
~2 s (trio and D alike), against ~140 ms after a real prefill; the earlier
"hangs" were this. Row 209 ran with no prefix cache (each slot prefilled,
~180 s). Rerun 4 = row 209's protocol exactly with D: no DS4_V41_PREFIX_CACHE,
no disk snapshot, plus a sequential cat of the shards first. Prediction:
byte-identical b3d28506bea89b19 on all four slots; C4 6.5-7.5 tok/s; < 25 min.
