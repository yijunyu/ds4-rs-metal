# Round 33 - the stall is fault service on the bind, so bind by copying

Written 2026-12-13, before the edit and before any KPI run.

Round 32 pinned the whole set (4,096 slots, 40.6 GB) and the count moved while the
step did not:

| term | round 31 | round 32 |
|---|---:|---:|
| hits | 23.8% | **78.3%** |
| misses / token | 292 | **83.4** |
| bytes asked / token | ~3.1 GB | **~0.87 GB** |
| command-buffer wait / token | 3.78 s | **3.83 s** |
| median step | 4,019.54 ms | **4,077.27 ms** |

F2 fired as written: with hits >= 60% and step >= 3.6 s, the stall is not
proportional to the miss count or to the bytes. What is left is the *bind*: every
miss still wraps the model mmap with `new_buffer_with_bytes_no_copy`, and the
GPU's first read of that buffer takes a page fault per 16 KB page - 640 per
10.5 MB slice. 83 misses/token x 640 pages = 53,120 faults/token, and 3.83 s of
wait over them is **72 us per fault**. A hit reuses an already-faulted buffer, so
the wait sits on the misses; that is why halving the misses moved nothing (the
30% of the draw path that is miss-bound dominates the per-layer wait).

## The round

Bind by copying: on a miss, `new_buffer_with_bytes` materialises the slice into a
fresh Metal buffer with one host memcpy out of the page cache (10.5 MB at a few
GB/s = 2-3 ms), and the GPU reads a pre-faulted buffer. `INKLING_EXPERT_BIND=nocopy`
restores round 32. The prefetch thread, the 4,096-slot cache and the residency
sampler stay as they are, so the miss count is the control.

The cost being traded: ~83 x 2 slices x ~2.5 ms of host memcpy = **0.2-0.4 s/token**
of host time, against the 2.5 s of GPU wait the faults currently price.

## Predictions, with the witness that decides each

P1. **Correctness unchanged.** Probe rel <= 5e-5, cosine >= 0.999999, argmax
    equal at all twelve positions; the 1,150-row window comparison at global
    rel <= 5e-6; the 4-token frame returns the identical four tokens.

P2. **The wait collapses and the host rises**: command-buffer wait **<= 1.2 s per
    token** (round 32: 3.83 s), host side **0.2-0.5 s per token** (round 32:
    0.24 s), median step **1.5-2.2 s**, i.e. **0.45-0.65 tok/s**. Witness: the
    decode stats line (wait / wall) and the reader's three steps. The miss count
    stays within 10% of round 32's 83.4/token - this round changes the bind, not
    the cache.

P3. **Every request stays inside 3,600 s** (prefill ~1,670-1,760 s + 128 x <= 2.2 s).

P4. **Residency sampling is unchanged**: 87-93% of the sampled pages, because the
    copy does not touch the page-cache state the sampler reads.

## Falsifiers

- F1: median step >= 3.5 s - the fault model is wrong: the wait is not
  per-page service on the bind, and the next lever is the kernel's own execution
  or the command-buffer serialisation.
- F2: host side > 1.2 s/token - the copy is slower than the faults it removes
  (round 29's 0.17-0.24 GB/s copy path stands even from a resident page cache).
- F3: probe, window or frame changes - the bind changed arithmetic.
- F4: reader exit 3, a Metal allocation failure, or a request over 3,600 s.
  The 40 GB cache plus copies must be watched for the allocation failure, not
  assumed away.
- F5: median step <= 1.2 s - the band is refuted low: the compute floor is lower
  than the 1.25 s the warm frame measured.

## What this round does not claim

Not the target. Even the top of the band is 10x below 6.49. Not a change to the
expert bytes, the cache policy, or the volume: the claim is only that the 72 us
per fault can be replaced by a ~2.5 ms host memcpy for the same slice. Not a
prefill change, and not a claim that the warm frame's 1.25 s is the floor - the
frame reuses one tiny expert set, and a 384-draw token may cost more than that.
