# Round 42 prediction (written 2026-12-07 03:40Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
Round 41's BATCH_INDEXER gain (+6.9%) rests on one clean A/B pair; its second A arm was
voided by the v41-prefill server. A ratio is only trusted after a re-run at a second
setting.

## Action
Same binary (ds4-server-r41, 2159019), same env; one more pair in the reverse order, B then
A, then A then B (BAAB), each arm behind the per-arm quiet gate; an arm that had to time out
of the gate is void.

## Prediction
- B over A by +3..+8% on each clean pair; indexer_score wall ~18-20 ms (B) vs 35-50 ms (A).
- byte identity b3d28506bea89b19 on every arm.
- C4 for B in 8.5-9.3.
- falsifiers: a clean pair with B - A < +1.5% (round 41's +6.9% was the window, not the
  lever); any sha change.
- if confirmed: DS4_V41_BATCH_INDEXER becomes default-on in the next commit.

## Observed (2026-12-07 05:01-05:11Z, lease held, every arm started quiet: ext reads 0-0.3 MB/s, no other ds4-server)
| arm | flags | C4 | batch wall | ms/call | indexer_score wall |
|---|---|---|---|---|---|
| 1 | B | 7.988 | 67.0 s | 495.2 | 21.0 ms |
| 2 | A | 7.601 | 70.5 s | 520.6 | 44.2 ms |
| 3 | A | 7.107 | 74.9 s | -- | -- |
| 4 | B | 7.507 | 71.0 s | -- | -- |
All four byte-identical, b3d28506bea89b19; cbs/call 184.0 on both flags.

Reading: B beats A in both clean pairs, +5.1% (1/2) and +5.6% (3/4), inside the predicted
+3..+8%. Together with round 41's +6.9% that is three pairs in two windows, +5.1..+6.9%:
the lever is confirmed at a second setting. The window itself was slower (host load1
3.3-5.8, someone else's CPU work) so no arm approaches the 9.236 best.

Verdict: confirmed (+5.1/+5.6%), KPI best unchanged at 9.236.
Action taken with this record: DS4_V41_BATCH_INDEXER is now default-on (=0 opts out).
Next: round 43, the device-resident phase-A -> phase-B hand-off (DEVICE-RESIDUAL.md).
