# Round 24 - what the 2.95 s/token prefill is actually waiting on

Written 2026-12-12, before the measurement. Round 23 cut the prefill's expert
reads 12.6x and the wall time only 1.31x (1,032,561.5 ms for 350 tokens,
2950.2 ms/token). Twelve times fewer reads and a 1.3x gain means the reads were
never the binding constraint; the remaining 2.95 s/token is either GPU work or
**synchronisation**: the session's `run` helper creates one command buffer per
dispatch, commits it and calls `wait_until_completed()` before returning.

## The round

Instrument the runner's command-buffer waits: every `run`/`run_groups` already
returns its wait time; accumulate it and the dispatch count, and print both
after the prefill under `INKLING_EXPERT_STATS=1`, against the prefill's own
wall time.

## Predictions, with the witness that decides each

P1. **The prefill is dispatch-bound.** The accumulated wait is at least 80% of
the prefill's 1032 s. Basis: the batched prefill issues ~50 dispatches per
token per layer (norm, projections, clips, convolutions, attention, sink, gate,
MoE matvecs), each followed by a full CPU/GPU barrier; at ~1032 s over 350 x 48
token-layers, 50 waits would each cost ~1.2 ms, which is the order these
barriers cost on this host.

P2. **The dispatch count is in the hundreds of thousands.** Predicted 500k-1.2M
for the run; the count itself is the next round's lever (batch a layer into one
command buffer).

P3. **The 8-token frame is unchanged.** The instrumentation adds a Cell read
and write per dispatch; the tokens and the prefill's distribution are
untouched.

P4. **The KPI stays 0.000.** No protocol run, and the window guard still
refuses 1135 > 1024.

## Falsifiers

- F1: the accumulated wait is below 80% of the wall - the GPU work dominates,
  and the next round must cut arithmetic (or precision), not dispatches.
- F2: the 8-token completion changes - the instrumentation touched behaviour.
- F3: no stats line - the accounting is not wired.

## What this round does not claim

Not a speedup, not a KPI, not the window. It measures the split between waiting
and computing, which decides whether the next round batches command buffers or
reduces arithmetic.
