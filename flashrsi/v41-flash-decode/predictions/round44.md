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
