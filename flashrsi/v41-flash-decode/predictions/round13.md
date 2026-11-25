# Round 13 prediction (written 2026-11-25 12:05Z, BEFORE measurement)

Policy: claude-opus-5.5. User choice "A": make the hot set explicit.

Cause (rows 212-217, plus the tensor census of 2026-11-25): the export is
66.0 GB of routed experts, 110.6 GB of per_layer_token_embd (indexed by token
id; one prompt uses 375 distinct rows, 0.32 GB) and 6.1 GB of everything else.
A whole-file cat fills the ~104 GB cache with embedding rows no prompt reads,
so the experts the per-position prefill and the decode need stay on disk.

Candidate (tool, no engine change): bench/v41_prewarm.py reads every expert,
every dense tensor and only the prompt's embedding rows (72.4 GB) with pread,
inside the window, before the server starts.

Arm: pinned four-slot C4 with D on row 209's protocol (no prefix cache).

Prediction:
- prewarm < 3 min; warm-up prefill <= 400 s (row 209: 360 s); decode step
  130-150 ms.
- All four slots byte-identical to b3d28506bea89b19.
- C4 6.5-7.5 tok/s.
- If the step is still ~2 s with the 72 GB resident, the cache is not the
  bottleneck and the cause is elsewhere (GPU mapping of the no-copy windows).
