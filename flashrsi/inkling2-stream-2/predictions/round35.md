# Round 35 - price the dense graph alone, at the protocol's own context

Written 2026-12-13, before the edit and before the measurement.

Six rounds have tried to move the ~4 s step by changing the expert path, and the
wait did not move: 3.78 s at 23.8% hits, 3.83 s at 78.3% hits, 3.13-3.52 s with
the slices copied into fresh buffers. Round 34 then showed the step is not a
function of context length either (5.44 / 5.09 / 14.88 s at 14 / 1,135 / 281
prompt tokens, in one process).

The campaign has never measured the two terms separately. Every number it has is
a sum of *dense-graph compute* and *expert bytes*, and the arguments have been
about how to split a 4 s total by inference. This round splits it by
construction: run the protocol with the expert kernels switched off.

## The instrument

`INKLING_EXPERT_PROBE=dense` skips the per-layer expert command buffer entirely,
so the layer's residual still runs, the attention still runs over the real
1,135-token context, the router still runs, and the LM head still runs - but no
expert slice is drawn, bound or read. The generated text is garbage by
construction; this is a stopwatch, not an answer.

Request: the frozen fixture (1,135 prompt tokens), 128 greedy tokens, one process,
4,096 slots, no-copy bind. The step's own `step(engine)` line is the reading, and
the decode stats line should show **zero draws** - which is the witness that the
expert path really was off.

## Predictions, with the witness that decides each

P1. **The step is dominated by the dense graph, not by the experts**: dense-only
     step **2.6-3.6 s** per token over 1,135 positions, i.e. 65-90% of the 4.0 s
     the full path costs. The experts' own share is then <= 1.4 s.

P2. **The decode stats line shows 0 draws, 0 hits, 0 misses, 0 cached bytes and
     0 slice reads**, so the skip is real and not a partial skip.

P3. **The dense step does not depend on residency**: it stays inside the band
     whatever the page cache does, because it reads no expert bytes. Witness:
     the step's own line across runs.

## Falsifiers

- F1: dense-only step <= 1.2 s - the dense graph is cheap and the experts (or
  something they trigger) carry >= 2.8 s of the 4 s after all; the next lever is
  then a fault/IO mechanism the campaign has not named.
- F2: dense-only step >= 3.8 s - the whole step is compute, and the volume, the
  cache, the prefetch and the bind were never the binding constraint.
- F3: the decode line reports non-zero draws - the probe did not take effect and
  the round measured the full path by mistake.
- F4: the request aborts or exceeds 3,600 s.

## What this round does not claim

Not a KPI round: the output is wrong by construction and the KPI carries at 0.245.
Not a claim that the dense graph can be made faster, only a measurement of what
share of the step it is. If P1 holds, the next round attacks the attention path
(the 1,188 single-kernel command buffers per token) and the expert I/O work is
declared closed for this volume.
