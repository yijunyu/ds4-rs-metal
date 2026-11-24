# Round 8 prediction (written 2026-11-24, BEFORE measurement)

Policy: claude-opus-5.5. Reader: python3 bench/v41_slots.py --slots 4 --json --dry-run
(pinned 1019+128 protocol, cache 96, prefix cache off), :8017/:8011 stopped
(user-approved), lease held.

Harness fix first (tool): the aggregate is now generated tokens over the UNION of
the decode windows. For a serialising worker this equals the old
sum(tok)/sum(window) exactly, so every stored C4 stays comparable; the old
formula would have reported the per-request rate under batching.

Candidate (serving): DS4_V41_SERVE_BATCH=1 + DS4_V41_BATCH_PROJECT=1 +
DS4_V41_BATCH_ATTN_OUT=1 -- ds4-server gathers the four concurrent streaming
completions and decodes them through step_batch (generate_ds41_batch).

Prediction:
- All four slots byte-identical to b3d28506bea89b19 (step_batch is bit-identical
  to serial, rows 201/203).
- Base arm C4 4.3-4.7 (rows 197-198).
- Batched arm C4 5.5-7.0 tok/s: one shared pass per token at ~0.72x of four
  serial steps (row 203), i.e. roughly 1.3-1.5x the base.
- The four decode windows overlap (each first chunk after all four prefills).
- If C4 rises less than 15%, the in-process 0.72x does not carry to the served
  step (e.g. the served step is already cheaper than the test walk's).
