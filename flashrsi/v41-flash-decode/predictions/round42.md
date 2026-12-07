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
