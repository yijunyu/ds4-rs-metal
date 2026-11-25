# Round 14 prediction (written 2026-11-25 14:27Z, BEFORE measurement)

Policy: claude-opus-5.5. Question left by row 218: does D (trio + MERGE +
PHASE_ATTN_OUT + PHASE_ATTN_HEADS) beat the trio on the SERVED path?

Protocol: one window, bench/v41_prewarm.py first, then pinned four-slot C4 on
row 209's protocol (no prefix cache), trio then D, same server binary (79e913f).

Prediction:
- Both arms byte-identical b3d28506bea89b19.
- trio C4 5.8-6.5; D C4 >= trio x 1.08 (the in-process step was 0.80-0.86x,
  rows 210/211; the served step carries part of it).
- If D <= trio x 1.02, the chain flags' in-process gain does not survive the
  served path, and D is dropped from the serving configuration.
