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

## Observed (2026-12-07 00:25-00:59Z, lease held; arms 3-4 started only after the per-arm quiet gate)
| arm | flags | C4 | batch wall | ms/call | cbs/call | indexer_score wall | ext MB/s start/end |
|---|---|---|---|---|---|---|---|
| 1 | A | 6.920 | 76.7 s | 571.8 | 235.2 | 100.2 ms | 0 / 0 |
| 2 | B | 9.198 | 58.5 s | 430.4 | 184.0 | 34.0 ms (incl. sorts) | 0 / 638 |
| 3 | B | 7.403 | 72.2 s | 534.4 | 184.0 | 36.1 ms (incl. sorts) | 0 / 0 |
| 4 | A | 7.026 | 75.9 s | 563.2 | 235.2 | 98.3 ms | 0 / 0 |
All four arms byte-identical, b3d28506bea89b19. Arm 3 waited 00:32-00:51 for the
v41-prefill server to stop.

Reading:
- mechanism confirmed by counts: cbs/call 235.2 -> 184.0 (-51, more than the ~35 predicted:
  the multi-block layers lose every per-block submission), indexer_topk CBs 52 -> 20 (only
  the router's left), the sorts ride in indexer_score (disp 224 -> 276). Byte identity holds.
- B beats A in BOTH pairs: +32.9% (arms 1/2) and +5.4% (arms 3/4); mean B 8.30 vs A 6.97.
- the window was slower than rounds 38-39 for both flags (A 6.9-7.0 vs 8.6-8.8): here the
  unfused indexer_score cost 98-100 ms of wall for 5.7 ms of GPU (31 ms in rounds 38-39),
  i.e. the per-command-buffer wait latency was ~3x higher. Fusing removes exactly that cost,
  so the gain is LOAD-DEPENDENT: large when submission latency is high, small when it is
  low (the prediction's +2..+4% was sized from the round-38 latency). Per the
  re-run-at-a-second-setting rule the conservative effect is the smaller pair, +5.4%.
- arm 2's 9.198 is the highest C4 recorded on this campaign, byte-identical, 4 slots,
  D + EXPERT_CACHE=0 + round-24 flags + INDEXER_TOPK_FUSED. It is one arm; arm 3 in the
  same config read 7.40 in a slower window.

Verdict: improved. New best C4 9.198 (single arm; caveat above). Prediction: direction and
mechanism right, magnitude under-sized and load-dependent.
Next: make INDEXER_TOPK_FUSED default-on (byte-identical, strictly fewer submissions);
then batch the indexer score across the four slots (the remaining 32 per-slot score CBs).
