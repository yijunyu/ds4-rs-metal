# Round 38 - the first KPI run against a process-scoped expert tier

Written 2026-12-13, before the reader is run.

Round 37 made the pin tier survive requests: the second request in one process
reported 9,216 hits, **0 misses, 0 slice reads** and unchanged pinned bytes, with
its step at 6,640 -> 1,995 ms. The step band was refuted high, and that gave the
campaign a cleaner decomposition than any previous round:

| term | per token | how it was measured |
|---|---:|---|
| dense graph (no expert command buffer) | **0.94 s** | round 35 probe at 1,135 tokens |
| expert kernels (1,188 per token, no I/O) | **~1.0 s** | round 37 pinned witness, 14 tokens |
| expert bytes | **0 s** | round 37: 0 reads, 0 misses |

The I/O term is now zero. What remains is compute, and this round prices it at the
protocol's own context for the first time.

## The run

The frozen reader, unchanged: `kpi_decode_tps.py`, the frozen fixture (1,135
prompt tokens), 128 greedy tokens, 3 runs in one server process, median reported.
`INKLING_EXPERT_PIN_GB=80`, `INKLING_EXPERT_CACHE=4096`, no-copy bind.

Run 1 pays for the tier: it draws the whole ~6,600-key set (~69 GB) and copies it
into anonymous memory at the volume's ~0.35 GB/s. Runs 2-3 should draw nothing at
all.

## Predictions, with the witness that decides each

P1. **Run 1 steps 5.0-7.5 s** (it pays 69 GB of copies over 128 tokens, ~1.5-2.5
     s/token on top of the steady state), **runs 2-3 step 1.9-2.4 s**, and the
     **median is 1.9-2.4 s = 0.42-0.53 tok/s**. Witness: the three `step(engine)`
     values and the reader's own median line.

P2. **The tier is what the median is made of**: run 1 reports 6,000-7,500 misses
     and 65-80 GB pinned, run 2 reports **0 misses and 0 slice reads** with the
     pinned bytes unchanged, and run 2's host term is <= 0.25 s/token.

P3. **Every request stays under 3,600 s**: run 1 2,300-2,800 s, runs 2-3
     1,800-2,100 s.

P4. **Correctness unchanged**: probe rel <= 5e-5, cosine >= 0.999999, argmax
     equal at all twelve positions; the frame emits the same four tokens.

## Falsifiers

- F1: median >= 3.0 s - the protocol context or memory pressure costs more than
  the 14-token witness says, and the tier's 3.33x does not transfer.
- F2: median <= 1.2 s - refuted low: dense 0.94 s plus expert kernels ~1.0 s is
  2.0 s of compute before any I/O.
- F3: run 2 reports > 2% misses or the tier stays below 55 GB.
- F4: reader exit 3, or any request over 3,600 s, or the process killed by memory
  pressure (the tier is 69 GB of anonymous buffers on a 128 GB machine).
- F5: probe, window or frame changes.

## What this round does not claim

Not the target. Even a perfect median of 2.0 s is 13x from 6.49. It claims the
first KPI movement since round 31 that is not noise: the expert bytes were 74-81%
of the step in round 35, and this round makes them zero per token at the protocol
length. The remaining 2 s is 0.94 s dense plus ~1.0 s of expert kernel execution,
and both are compute levers with no volume dependency.
