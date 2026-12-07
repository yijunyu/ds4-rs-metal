# Round 40 prediction (written 2026-12-07 00:17Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
Round 39: DS4_V41_INDEXER_TOPK_FUSED fused only 12 of the 32 per-slot indexer sorts
(cbs/call 235.2 -> 222.4); the other 20 have n_comp wider than one argsort threadgroup
and went through indexer_topk's multi-block path, one submission per block.

## Action
Same flag, now also for the multi-block shape: every block's argsort is encoded into
the indexer score's command buffer at its byte offset, and the per-block lists are
merged on the host exactly as indexer_topk merges them (same nth, same per-block want,
same stable descending sort, same truncate). Binary: scratch copy ds4-server-r40.
ABBA, A = D + EXPERT_CACHE=0 + round-24 flags, B = A + INDEXER_TOPK_FUSED=1.
Each arm waits for a quiet host (no other ds4-server, external reads < 30 MB/s);
an arm that cannot start quiet within 30 min is void.

## Prediction
- indexer_topk CBs 52 -> 20 per call (only the router's sorts left); cbs/call 235 ->
  ~200 (the multi-block layers also lose their extra per-block submissions).
- ms/call 450 -> ~435 (-15 ms); C4 8.78 -> ~9.05 (+2..+4%): a new best over 8.908
  if the A arms reproduce round 39's 8.78.
- byte identity b3d28506bea89b19 on every arm.
- falsifiers: cbs/call drops by < 25 (path not taken); any sha change (merge differs);
  B - A < +1% on the clean pair(s) (submission count is not what costs the time).
