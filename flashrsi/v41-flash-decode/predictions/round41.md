# Round 41 -- plan and prediction (written 2026-12-07 01:05Z, BEFORE any measurement)

Policy: claude-opus-5.5.

## Harness change landed first (no KPI claim)
DS4_V41_INDEXER_TOPK_FUSED is now DEFAULT ON (=0 opts out), both v41_step.rs call sites.
Justification: round 40 showed it byte-identical (b3d28506bea89b19, four arms) with strictly
fewer submissions (235.2 -> 184.0 cbs/call) and B > A in both ABBA pairs. The KPI reader no
longer needs the flag; the round-40 B arm IS the new default.

## Where the step goes now (round 40 arm 2, 430.4 ms/call, 272.1 GPU, 184 CBs)
| site | n | wall | gpu | wall-gpu |
|---|---|---|---|---|
| routed_moe     | 40 | 177.2 | 131.5 | 45.7 |
| attn_project   | 40 | 136.0 | 106.9 | 29.1 |
| indexer_score  | 32 |  34.1 |   7.3 | 26.8 |
| attn_out_chain | 32 |  34.8 |  19.8 | 15.0 |
| compressor     | 16 |  12.7 |   1.1 | 11.6 |
indexer + compressor: 48 CBs, 46.8 ms wall for 8.4 ms GPU -- 38 ms (8.9%) is still
per-slot submit/wait.

## Cause
indexer_score and compressor each submit and wait once PER SLOT inside phase A's slot
loop (v41_step.rs decode_step_batch), because the slot's own gather + attention consume
the selection immediately.

## Action (multi-step; this round = step 1)
Split phase A on the indexer layers into two passes: pass 1 runs every slot's project +
compressor and ENCODES its indexer score+sort into one shared command buffer (no wait);
one wait; pass 2 reads each slot's selection and runs gather/attention/output chain.
Gate: DS4_V41_BATCH_INDEXER=1, default off until measured.

## Prediction
- indexer_score CBs 32 -> 8 per call; cbs/call 184 -> ~160; indexer_score wall
  34 -> ~12 ms; ms/call 430 -> ~410 at round-40 latency.
- C4 +3..+6% over the default at equal latency; byte identity unchanged.
- falsifiers: cbs/call does not fall by >= 20; any sha change; B - A < +1.5% on two
  clean pairs.

## Addendum before measuring (01:20Z) -- what was built, prediction re-stated
Built: decode_step_batch's phase-A slot loop runs twice on indexer layers when
DS4_V41_BATCH_INDEXER=1 (and the fused top-k is on). Pass 1 per slot: project, compressor,
then v41_bridge indexer_select_submit -- encode chain + score + fused sorts and COMMIT,
no wait (score/sort buffers are non-pooled so no later stage can recycle them). Pass 2 per
slot: indexer_select_collect (wait on that slot's buffer; free after the first) then the
unchanged gather / attention / output chain. Non-indexer layers and the flag-off path run
one pass, as before.
One submission per slot remains (each slot's compressor waits in between, so the four
cannot share an uncommitted buffer safely); what is removed is three of the four WAITS
per indexer layer and the GPU idling behind them.
Re-stated prediction (replaces the CB-count line above):
- cbs/call stays ~184 (+/-4); indexer_score site wall 34 -> <= 20 ms.
- ms/call -10..-20 at round-40 latency; C4 +2..+5% over A (A = default, fused top-k on).
- byte identity b3d28506bea89b19 on every B arm (else B void and the flag is wrong).
- falsifiers: indexer_score wall drops < 8 ms; sha change; B - A < +1.5% on clean pairs.

## Observed (2026-12-07 02:57-03:37Z, lease held; per-arm quiet gate)
Binary ds4-server-r41 (2159019). A = default (fused top-k on), B = A + DS4_V41_BATCH_INDEXER=1.
| arm | flags | C4 | batch wall | ms/call | cbs/call | indexer_score wall (gpu) |
|---|---|---|---|---|---|---|
| 1 | A | 7.600 | 70.3 s | 520.5 | 184.0 | 38-52 ms (7.4-7.7) |
| 2 | B | 8.121 | 66.1 s | 487.1 | 184.0 | 20.0 ms (1.8) |
| 3 | B | 9.236 | 58.4 s | 428.6 | 184.0 | 18.1-18.7 ms (1.8) |
| 4 | A | void  | -- | -- | -- | waited 03:06-03:37 for the v41-prefill server (srv=1, 360-650 MB/s) and was stopped rather than run contaminated |
All B arms byte-identical, b3d28506bea89b19 (arm 1 too).

Reading:
- mechanism as predicted: cbs/call unchanged (184.0), indexer_score wall 38-52 -> 18-20 ms
  (prediction: <= 20 ms); the GPU time charged to the site falls to 1.8 ms because the
  slots' buffers now overlap with the host's next-slot work.
- clean pair (arms 1/2): B +6.9% over A. Arm 3 (B, quietest window, load1 2.7) read 9.236,
  the highest C4 on this campaign, above round 40's 9.198.
- the second A arm is missing, so the effect rests on ONE pair (+6.9%, inside the predicted
  +2..+5% band's upper edge and above it); the ratio has not been re-run at a second setting.

Verdict: improved. New best C4 9.236 (single arm, byte-identical). Caveat: one clean pair.
Next: re-run one A/B pair to settle the size, then make BATCH_INDEXER default-on.
