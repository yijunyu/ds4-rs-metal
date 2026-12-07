# Round 39 -- cause analysis and prediction (written 2026-12-06 23:25Z, BEFORE any code change)

Policy: claude-opus-5.5.

## Where the D step goes (round 38 arm 1, config D + EXPERT_CACHE=0, COST=1, 4 slots)
decode_step_batch: 460.4 ms/call wall, 272.4 ms GPU-busy (59.2%), 235 command buffers/call.
| site | n CBs | wall ms | gpu ms | wall - gpu |
|---|---|---|---|---|
| routed_moe     | 40 | 178.4 | 130.1 | 48.3 |
| attn_project   | 40 | 135.4 | 104.5 | 30.9 |
| attn_out_chain | 32 |  34.5 |  19.2 | 15.3 |
| indexer_score  | 32 |  31.8 |   4.7 | 27.1 |
| indexer_topk   | 52 |  16.4 |   2.7 | 13.6 |
| compressor     | 16 |  13.1 |   1.0 | 12.1 |
| matvec_q5_K    | 12 |  10.6 |   8.7 |  1.9 |
| engram_pool + hc_sum_norm | 12 | 5.1 | 1.7 | 3.4 |
The indexer path (score + topk + compressor) is 61.3 ms of wall for 8.4 ms of GPU:
52.8 ms (11.5% of the step) is per-command-buffer submit/wait latency, ~0.5-0.85 ms
per CB. indexer_score runs n=32 = 8 indexer layers x 4 slots: ONE CB PER SLOT PER
LAYER (v41_step.rs:938 / v41_bridge.rs indexer_score_one_dev), even under
SERVE_BATCH, while routed_moe/attn_project are already slot-batched.

## Cause
The indexer score (and its topk) is encoded and committed per slot; the four slots'
work is independent and could share one command buffer per layer.

## Action (next)
Batch the indexer score across the four slots: one CB per indexer layer carrying the
four slots' chained q-matvec/rope/quantize/w-matvec/score encoders, one wait, then
the four host topks. Gate behind DS4_V41_BATCH_INDEXER=1; default off until measured.

## Prediction
- indexer_score CBs 32 -> 8 per call; its wall 31.8 -> ~10 ms (-22 ms).
- step 460 -> ~438 ms/call: C4 8.60 -> ~9.0 (+4..+6%), a new best if >= 8.91.
- byte identity b3d28506bea89b19 unchanged (same kernels, same order per slot).
- falsifiers: indexer_score wall drops < 10 ms (the latency is not per-CB but per
  host stage, e.g. sync_key_cache uploads); C4 gain < +2% on two clean pairs;
  any sha change (the batching reordered something it must not).

## Addendum before measuring (23:36Z) -- the action is narrowed, prediction re-sized
Batching the indexer across slots needs phase A split around the indexer (each slot's
compressor appends to index_cache before its own score, and the score feeds the same
slot's attention), which is a restructure. This round takes the separable half first:
DS4_V41_INDEXER_TOPK_FUSED=1 encodes the top-k argsort into the indexer score's own
command buffer, reading the score buffer on the device (v41_bridge.rs
encode_argsort_block / indexer_select_one_dev; both v41_step.rs call sites). That
removes the 32 per-slot-per-layer "indexer_topk" submissions and their score
re-uploads; the 20 router top-k submissions are untouched.
Re-sized prediction (replaces the one above for this round):
- indexer_topk CBs 52 -> 20 per call, cbs/call 235 -> ~203; its wall 16.4 -> ~6 ms.
- step 460 -> ~450 ms/call: C4 8.60 -> ~8.75-8.85 (+1.5..+3%); NOT a new best alone.
- byte identity b3d28506bea89b19 (same kernel, same input values).
- falsifiers: cbs/call does not drop by ~32 (the flag did not switch the path);
  indexer_score wall grows by more than the topk saving (the fused sort serialises
  behind the score); any sha change.
Binary for both arms: scratch copy ds4-server-r39 (the parallel session rebuilds
target/release), arms differ only by the env flag.

## Observed (2026-12-06 23:59 - 2026-12-07 00:12Z) -- run aborted, inconclusive
Watcher-gated start at 23:59 (load5 5.95, external reads 0). At 00:02:57 the v41-prefill
session started target/release/ds4-server on /Volumes/T7 Shield (DeepSeek-V4-Flash-MXFP4,
42 GB RSS, port 8800) while this campaign held the ultrahub lease; external reads went to
550-630 MB/s for the rest of the run.
| arm | flags | C4 | batch wall | cbs/call | ms/call | indexer_topk CBs |
|---|---|---|---|---|---|---|
| 1 | A | 8.784 | 61.8 s | 235.2 | 450.7 | 52 |
| 2 | B (TOPK_FUSED) | 3.233 | 161.3 s | 222.4 | 1226.4 | 40 |
Both byte-identical b3d28506bea89b19. Arms 3-4 aborted (contaminated); lease released.

What the run still shows (counts, not times, so contamination-free):
- the flag switches the path and keeps byte identity: 12 sorts moved into the score CB
  (score disp 224 -> 236, topk CBs 52 -> 40, cbs/call 235.2 -> 222.4).
- but only 12 of the 32 indexer sorts fused, not 32: the other 20 take the multi-block
  path (n_comp needs more than one argsort threadgroup) and still submit separately.
  The first falsifier fires in part: cbs/call fell by 13, not ~32.
- arm 1 (A, 8.784, 450.7 ms/call) is the best D-protocol reading so far, 1.4% under the
  8.908 best, before the other server's load ramped.

Verdict: inconclusive (no clean B arm). Next: fuse the multi-block case too (encode every
block's argsort into the score CB at offsets, merge the per-block top lists on the host,
which is what indexer_topk already does after N submissions), then re-run ABBA in a window
agreed with the v41-prefill session.
