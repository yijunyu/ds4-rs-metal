# Round 24 prediction (written 2026-11-26 19:23Z, BEFORE measurement)

Policy: claude-opus-5.5. Row 228: C4 7.836 with BATCH_PROJ + BATCH_CHAIN, step 506 ms,
GPU 291 ms, 332 cbs; chain_a off under BATCH_PROJ (attn_out_chain wall 126 ms);
chain_b's per-slot shexp/tail raised routed_moe GPU 97 -> 140 ms.

Two levers in parallel worktrees, measured ABBA in the snapshot loop:
- (a) DS4_V41_BATCH_CHAIN_PROJ=1: chain_a carries the batched open project.
- (b) DS4_V41_CHAIN_B_SHEXP_N=1: shared expert + tail N-column inside chain_b's buffer.

Prediction:
- (a): cbs 332 -> <= 250, step 506 -> ~430 ms, C4 ~9.
- (b): routed_moe GPU 140 -> <= 105 ms, step -30 ms.
- (a)+(b): step <= 400 ms, C4 >= 10; byte-identical b3d28506bea89b19, else rejected.
