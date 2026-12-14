# Round 40 - the cold fill must not hold two expert tiers at once

Written 2026-12-14, before the edit and before the reader.

Round 39 found the mechanism that decides the KPI's median: a fresh process's
run 1 fills the 69 GB pin tier **while also holding 40.6 GB of no-copy LRU
buffers**, the pair drives 59,443,206 pages of compression (~950 GB of churn) in
one decode, and run 2 - the run the median is drawn from - spends its time
decompressing that debt. Its warm steady state, measured clean in round 39's
second request, is **1,801 ms mean, 1,761 ms p50, zero compressions**.

The LRU buys nothing in this configuration. Once the pin tier is on, a warm draw
always hits the pin, and a cold draw is never repeated, so the 4,096-slot cache
holds only keys the tier is about to own anyway. It exists solely because the
tier is capped and the LRU is the fallback for keys beyond the cap - and the
drawn set (69 GB) fits the 80 GB budget.

## The round

`INKLING_EXPERT_CACHE=0` turns the LRU off while the pin tier serves. One guard
has to change for that to be legal: the eviction loop is
`while order.len() >= cap { if let Some(old) = order.pop_front() {...} }`, which
spins forever at cap 0 when the order is empty. It becomes
`while !order.is_empty() && order.len() >= cap`.

Reader run unchanged: frozen fixture, 1,135 prompt tokens, 128 greedy tokens, 3
runs in one process, `INKLING_EXPERT_PIN_GB=80`, `INKLING_EXPERT_CACHE=0`.

## Predictions, with the witness that decides each

P1. **The cold fill gets cheaper**: run 1 steps 6.5-8.5 s against round 38's
     8.42, and its host term falls below 2.7 s/token because 40.6 GB of competing
     buffers and their evictions are gone.

P2. **The median leaves the decompression run**: run 2 steps 2.0-2.8 s (round 38:
     3.15), run 3 1.6-2.0 s, and the **median is 2.0-2.8 s = 0.36-0.50 tok/s**.

P3. **The tier still holds**: runs 2-3 report 0 misses, 0 slice reads and 69 GB
     pinned; run 1 reports ~6,500 misses and 0 evictions.

P4. **Every request stays under 3,600 s**, and the probe/window/frame are
     unchanged (not rerun by this round).

## Falsifiers

- F1: median >= 3.1 s - removing the second tier does not change the median, so
  the cold fill's compression is not what run 2 pays.
- F2: median <= 1.5 s - refuted low: round 39's clean warm request was 1,801 ms.
- F3: run 1's miss count moves outside 5,500-7,500 - the routing changed and the
  A/B is not the LRU.
- F4: reader exit 3 or a request over 3,600 s.
- F5: probe, window or frame changes.

## What this round does not claim

Not the target, and not a new mechanism: it removes a component that the pin tier
made redundant and tests whether the median - currently the decompression run -
moves to the 1.8 s steady state that round 39 measured directly. If it does, the
KPI is ~0.5 and the next levers are compute (2,340 kernels/token) and the prefill,
which still reads 13,232 expert slices through the page cache per run.
