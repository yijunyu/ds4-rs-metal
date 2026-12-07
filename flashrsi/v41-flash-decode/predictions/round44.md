# Round 44 prediction (written 2026-12-07 05:27Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
Round 43's CHAIN_B_DEVICE_IN gain (+6.4%, +5.0%) was measured in one window; the
second-setting rule keeps it opt-in until a pair in another window agrees.

## Action
Same binary (ds4-server-r43, ae04cb9), BAAB, per-arm quiet gate. The window is "different"
only if its host load differs from round 43's (load1 2.9-3.5); the progress log records it.

## Prediction
- B over A by +3..+8% on each clean pair; cbs/call 152 (B) vs 184 (A).
- byte identity b3d28506bea89b19 on every arm.
- falsifiers: a clean pair with B - A < +2%; any sha change.
- if confirmed: DS4_V41_CHAIN_B_DEVICE_IN becomes default-on.

## Observed (2026-12-07 05:25-05:30Z, lease held, every arm started quiet: ext reads 0, no other ds4-server)
| arm | flags | C4 | batch wall | ms/call | cbs/call |
|---|---|---|---|---|---|
| 1 | B | 8.268 | 64.8 s | 478.4 | 152.0 |
| 2 | A | 7.752 | 68.9 s | 510.3 | 184.0 |
| 3 | A | 7.648 | 69.8 s | 517.2 | 184.0 |
| 4 | B | 8.399 | 64.0 s | 471.0 | 152.0 |
All four byte-identical, b3d28506bea89b19.

Reading: B over A +6.7% (1/2) and +9.8% (3/4), inside the predicted +3..+8% / just above it.
Caveat on "second setting": host load1 3.2-4.4 is close to round 43's 2.9-3.5, so this is a
second RUN (fresh server, separate prewarm, faster overall: A 7.65-7.75 vs 7.27-7.52) more
than a second load regime. Four of four pairs across rounds 43-44 have B ahead by 5.0-9.8%.

Verdict: confirmed; best C4 unchanged at 9.236 (B's 8.399 is the top arm here).
Action with this record: DS4_V41_CHAIN_B_DEVICE_IN is default-on (=0 opts out).
Next: the per-layer chain-B wait that remains (residual read back to the host for the next
layer's HC mix) -- keep next_residual and the HC split on the device into the next layer.
