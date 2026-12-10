# Round 8 — the cache at the protocol's generation length

Written 2026-12-10, before the 128-token trace is run.
No engine change. The round extends the expert trace from the 69 positions of round 5 (5 prefill +
64 decodes) to **133 positions** (5 prefill + 128 decodes), the frozen protocol's generated length,
and re-estimates the per-layer LRU hit rate there. The cache itself is the offline simulator; the
session runs with the cache off so the trace is the router's selection stream and the run is not
slowed by 49 GB of f32 residency.

## What was read before predicting

- Round 5's 69-position trace: 38.4% at 8 slots, 61.7% at 32, 75.8% at 96, 76.9% at 128; the
  distinct set per layer was 61-223 (median 122).
- The 69 positions are 64 decodes, half the frozen protocol's 128. The hit rate is a property of
  the router's stream, not of the cache, so a longer trace is a longer sample of the same quantity.
- The session decodes one token in ~4 s warm and ~9.5 s in the contended phase of round 5; 133
  positions is 10-21 minutes, which is the cost of the round.
- Round 7 showed the f32 cache's time interaction; this round does not repeat it. The trace is a
  count-based measurement, independent of the clock and of the page cache.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | no engine change; the served arm keeps refusing at load, so the reader still reads zero |

The round's **witnesses**, stated as predictions too:

- **W1** the trace has **133 positions x 48 layers x 8 ids**, every id **< 384**;
- **W2** the 8-slot per-layer LRU hit rate over the trace is **30-45%** (point estimate ~38%, the
  69-position value);
- **W3** the frozen KPI reader still returns `0.000` with exit 0.

The 32-, 96- and 128-slot rates and the per-layer distinct counts are reported as observations.

## Falsifiers

- **F1** the trace is missing, short, or has a row count other than 133 x 48;
- **F2** an expert id is `>= 384`;
- **F3** the 8-slot hit rate falls outside 30-45% → the 69-position sample was not representative,
  and the M3 cache band must be re-derived;
- **F4** the reader exits 3, or reports a rate above 0.

## What this round is not

It is not the served path, not a kernel and not a time measurement. It tightens the one number M3's
expert-cache band rests on — the hit rate at the protocol's own generated length — without adding
a lever whose wall-clock behaviour would depend on the host's phase.
