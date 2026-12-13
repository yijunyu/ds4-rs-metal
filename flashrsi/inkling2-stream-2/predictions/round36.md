# Round 36 - pin the whole expert set into anonymous memory, once per process

Written 2026-12-13, before the edit and before any KPI run.

Round 35 priced the two terms at the protocol's own context:

| term | per token | share |
|---|---:|---:|
| dense graph (attention, router, norms, head) | **0.94 s** | 19-23% |
| expert bytes | **3.0-4.1 s** | 74-81% |

And the expert term now prices cleanly: ~0.87 GB of miss bytes per token at round
32's 78% hit rate against 3.0-4.1 s is 0.21-0.29 GB/s, the USB volume's own
measured speed. The misses are cold reads, not page-cache hits. Round 32's
4,096-slot cache held 40.6 GB and still evicted 6,584-7,274 times, so the drawn
set is **~6,100-6,800 distinct keys, ~73 GB** - not the 3,072 the round assumed.

The campaign has read 0.87 GB/token from a 0.3 GB/s volume for 128 tokens, i.e.
~111 GB per request, when the whole set is 73 GB. Reading each slice **once per
process** into anonymous memory and keeping it is the only way to stop paying
that: 73 GB at 0.3 GB/s is ~240 s, paid once, against 3.0-4.1 s x 128 = 380-520 s
per run today.

Round 29 tried a resident copy cache and was refuted - but it copied **every
miss** into a 31 GB cache that could not hold the set, so it re-copied 39 GB per
24-token request. Round 33's copy bind was the same mistake at a different scale.
This round copies **once per key**, never evicts, and sizes the budget to the set.

## The round

`INKLING_EXPERT_PIN_GB=<n>` adds a second tier: on a key's first draw the slice is
materialised into anonymous Metal buffers (`new_buffer_with_data`, so the bytes
are owned by the process and cannot be evicted) and kept until that budget is
exhausted; every later draw hits it with no read at all. Beyond the budget the
no-copy LRU serves, exactly as in round 31. Default 0 = off, so the measured best
is unchanged unless the env asks.

## Predictions, with the witness that decides each

P1. **Correctness unchanged** for the A/B arm: probe rel <= 5e-5, cosine >=
     0.999999, argmax equal at all twelve positions; the frame returns the same
     four tokens (the pinned bytes are the same bytes, so any change means a bug).

P2. **The pinned set fills to 55-75 GB and then every run after the first steps
     near the dense floor**: witness first, then the reader. Witness: two
     identical 1,135-token requests in one process - the first pays the copies,
     the second should step at **<= 1.4 s**. Reader: median (run 2) **1.0-1.4 s**,
     i.e. **0.71-1.00 tok/s**, with run 1 at 2.6-3.4 s (it pays ~73 GB of copies).

P3. **The pinned tier reports >= 60 GB cached and the miss rate in run 2 falls
     below 2%** on the decode stats line.

P4. **Every request stays inside 3,600 s.**

## Falsifiers

- F1: the witness's second request steps >= 2.0 s - a pinned buffer still faults,
  or Metal copies lazily, and the whole tier is not what it claims to be.
- F2: the tier cannot exceed 30 GB (allocation failures, or the process is killed)
  - the machine's memory, not the mechanism, is the wall.
- F3: probe, window or frame changes.
- F4: reader exit 3, or a request over 3,600 s.
- F5: median <= 0.7 s - refuted low: the dense graph alone measured 0.94 s.

## What this round does not claim

Not the target: even a perfect pin leaves the 0.94 s dense graph, i.e. 1.06 tok/s
at best, 6x below 6.49. It claims only that the expert term can be paid once
instead of every token, and it names its own risk - 73 GB of anonymous buffers on
a 128 GB machine that also mmaps a 190 GB model.
