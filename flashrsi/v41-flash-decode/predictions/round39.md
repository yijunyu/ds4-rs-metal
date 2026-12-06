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
