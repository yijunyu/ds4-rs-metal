# Round 38 prediction (written 2026-12-06 21:50Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
Round 34 measured DS4_V41_BATCH_ATTN_OUT=1 (O_proj read once for all four slots
instead of four times) at +12.9% (A1 5.201 -> B1 5.874), but under the drifted
protocol (EXPERT_CACHE=96, no PIN_EXPERTS). Round 37 showed the correct D
protocol (EXPERT_CACHE=0) reads 8.46 at HEAD. The lever has never been read
under the protocol the 8.908 best was taken on.

## Action
HEAD only, one binary. Env = round 37's pinned round-24 environment
(D with EXPERT_CACHE=0 + PIN_EXPERTS SERVE_BATCH BATCH_PROJ BATCH_CHAIN
BATCH_CHAIN_PROJ CHAIN_B_SHEXP_N PREFIX_CACHE PREFIX_DISK COST).
  A = that env; B = A + DS4_V41_BATCH_ATTN_OUT=1.
Prewarm, then A, B, B, A with bench/v41_slots.py --slots 4 --json --dry-run --warmup.
Host gate: 1-minute load average logged before every arm; an arm started above
load 6 or with another GPU/CPU-heavy tenant is void, not averaged.

## Prediction
- B over A by +6..+13% on the clean pairs (smaller than round 34's +12.9%:
  under BATCH_CHAIN_PROJ chain_a already carries the batched project, and round
  24 cut attn_out_chain wall 132 -> 35 ms, so less O_proj overhead is left).
- B reads 9.0-9.6 C4: a new best over 8.908 if the A arms reproduce ~8.5.
- byte-identical b3d28506bea89b19 on every arm, else the arm is rejected.
- falsifiers: B - A < +3% (the lever is subsumed by BATCH_CHAIN_PROJ under D);
  B faults or loses byte identity (the reorder conflicts with CHAIN_PROJ);
  A arms below 7.5 on a quiet host (round 37's 8.46 was itself a high).
