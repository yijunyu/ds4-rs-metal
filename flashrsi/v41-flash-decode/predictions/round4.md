# Round 4 prediction (written 2026-11-23, BEFORE measurement)

Policy: claude-opus-5.5. Benchmark: pinned 1019+128 Coder protocol, four slots.
Reader: python3 bench/v41_slots.py --slots 4 --json.

Candidate: serve with DS4_V41_BF16_SKIP=1 (drop every ds41_bf16 round, 551 of
2480 dispatches a step). It passed the relaxed gate: --full text IDENTICAL,
sha b3d28506bea89b19 (row 196).

Cause: "the decode step is encode-bound on many tiny dispatches" -- row 149
priced the BF16 programme at 2.3 ms of 77 ms GPU, but the step wall is ~160-220
ms with ~30 ms of encode, so removing 22% of dispatches should also cut host
encode time, which row 149 did not measure.

Prediction:
- metric C4 (four-slot aggregate tok/s), direction UP, magnitude +3% to +10%
  over the same-session base (base ~6.9).
- per-slot step(engine) DOWN by 5-15 ms.
- If C4 moves less than +2% (inside drift), the cause is wrong: dispatch count
  is not what bounds the wall at four slots.

Protocol: A/B/A in one quiet window (:8017 and :8011 stopped, approved by the
user 2026-11-23): base, BF16_SKIP, base. Credit only if the skip arm beats BOTH
base runs.
