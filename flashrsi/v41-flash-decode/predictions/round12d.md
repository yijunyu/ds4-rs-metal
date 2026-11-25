# Round 12d isolation prediction (written 2026-11-25 10:55Z, BEFORE measurement)

Rows 212-215: four-slot D never completes its first measured slot, while
single-slot D (fresh prefill) and four-slot trio (no snapshot) complete.
Binary 79e913f (adopt restores rings after the mirror reset).

Window: cat shards 1-5 then 6, then two arms, 8 tokens a slot, 12 min cap each,
DS4_V41_PREFIX_CACHE=1 DS4_V41_PREFIX_DISK=/Volumes/Data/coder/v41-prefix.
- T: trio, four slots. Isolates the chain flags.
- S: D, one slot, two sequential runs after the warm-up (three adopts in one
  server). Isolates D + adopt + a second session.

Prediction: T completes (slots byte-identical to each other); S hangs on its
first post-warm-up request -> the fault is D after a second adopt, not
concurrency. If both complete, the earlier stall was cache-bound (shard 6
evicted by the read order) and the full round 12 can be rerun with shard 6
read last.
