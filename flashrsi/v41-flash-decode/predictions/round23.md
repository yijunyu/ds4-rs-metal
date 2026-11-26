# Round 23 prediction (written 2026-11-26 18:50Z, BEFORE measurement)

Policy: claude-opus-5.5. Row 227: the batched 4-slot step is 657 ms (GPU 303 ms, 876
command buffers) against 144 ms (GPU 79, 119 cbs) single; attn_project reads weights per
slot (GPU 133 vs 34 ms).

Two opt-in levers, built in parallel worktrees, measured in the 2-minute snapshot loop
(D + PIN_EXPERTS + SERVE_BATCH + PREFIX_DISK), each alone and then both:
- L1 DS4_V41_BATCH_PROJ=1: N-column projections reading each weight once.
- L2 DS4_V41_BATCH_CHAIN=1: the batched walk's submissions chained as in D.

Prediction:
- L1: attn_project GPU 133 -> <= 60 ms; step 657 -> ~560 ms; C4 ~6.9-7.2.
- L2: cbs 876 -> <= 250; step 657 -> ~450-520 ms; C4 ~7.7-8.9.
- L1+L2: step <= 400 ms, C4 >= 10.
- All arms byte-identical b3d28506bea89b19; an arm that is not is rejected whatever its speed.
