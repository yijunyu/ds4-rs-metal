# Round 5 prediction (written 2026-11-23, BEFORE measurement)

Policy: claude-opus-5.5. Benchmark: pinned 1019+128 Coder protocol, four slots.
Reader: python3 bench/v41_slots.py --slots 4 --json (now with per-chunk stamps).

Candidate (tool/harness): record a timestamp per streamed chunk in each slot and
report the inter-chunk gaps, so a slot's decode window can be split into decode
and stall.

Cause: "the four-slot decode window counts time the slot spent waiting for other
slots' prefill". Row 197 saw per-request prefill of ~190-228 s and one slot whose
window was 214 s against ~25 s for the others. If the single GPU worker switches
to another request's prefill after a slot has streamed its first token, that
slot's window absorbs a whole prefill.

Prediction:
- Every slot's median inter-chunk gap is 0.15-0.30 s (the ~5 tok/s step).
- Any slot whose window exceeds 60 s carries one or more stalls, each 150-250 s
  (one prefill), and the window minus its stalls is 20-40 s.
- If an outlier window shows no stall (gaps uniformly slow), the cause is wrong:
  the slot decoded slowly, it did not wait.
- If no outlier occurs in this run, the round is inconclusive for the cause.
