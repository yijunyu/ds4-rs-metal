# Round 30 - prefetch only what is not resident: the madvise is now the host term

Written 2026-12-13, before the edit and before any KPI run. Round 29 measured the median
step at 4,167.92 ms (0.240 tok/s, up from 0.203) and, for the first time, decomposed it:

| term | round 28 | round 29 |
|---|---|---|
| command-buffer wait per token | 3.98 / 4.65 / 4.73 s | **2.08 / 2.02 / 2.16 s** |
| host side of the step per token | 0.23 s | **2.08 / 2.07 / 2.14 s** |
| page-cache residency of the drawn slices | not measured | **88.6 / 89.5 / 88.7%** |

The prefetch did not delete the wait, it moved it: `MADV_WILLNEED` on a 10.02 MB slice costs
**2.7 ms of host time** (768 calls per token = 2.07 s), and the GPU's fault stalls fell by
the same ~2.4 s per token. The bytes were never the problem at this point - 88.6% of the
drawn pages are already in the page cache, so ~7 of every 8 prefetches ask the kernel to
read pages it already holds.

## The round

Check residency before deciding: `mincore` the two slices (the sampler already does this
every 8th draw), and issue `MADV_WILLNEED` only when the slice is not already resident
(< 90% of its pages). Everything else - the no-copy binding, the 384-slot cache, the
per-layer command buffer - is unchanged. `INKLING_EXPERT_PREFETCH=always` restores round
29's unconditional behaviour, `=0` disables prefetch entirely, so the three policies are
A/B-able from one binary.

## Predictions, with the witness that decides each

P1. **Correctness unchanged.** Probe rel <= 5e-5, cosine >= 0.999999, argmax equal at all
     twelve positions; the 1,150-row window comparison at global rel <= 5e-6; the 4-token
     frame returns the identical four tokens.

P2. **The host term is the madvise, and gating it removes it**: the host side of the step
     falls from ~2.07 s to **<= 0.5 s per token**, and the median step lands at
     **2.5-3.2 s**, i.e. **0.31-0.40 tok/s**. Witness: the decode stats line's wait and
     wall, and the reader's three `step(engine)` values.

P3. **Every request stays inside 3,600 s** (prefill ~1,700-2,000 s + 128 x <= 3.2 s).

P4. **Residency holds at >= 85%** with the gate on: the 12% of draws that are not resident
     are exactly the ones that still get prefetched, so the page cache keeps up and the
     disk traffic stays ~0.4 GB/token.

## Falsifiers

- F1: median step >= 3.9 s - the gate saved less than half the host term, so the 2.7 ms is
  not the madvise call itself (it would be the dispatch of 640 page faults it triggers);
  the next lever is then asynchronous prefetch off the critical path, not gating.
- F2: probe, window comparison or frame changes - the gate changed arithmetic (it cannot:
  it only skips a readahead) or the build is not the one measured.
- F3: reader exit 3 (bind, timeout, transport) - the protocol did not finish.
- F4: median step <= 2.4 s (KPI >= 0.417) - the band is refuted low.
- F5: residency falls below 70% - the gate is too aggressive and the page cache decays;
  the threshold, not the mechanism, is wrong.

## What this round does not claim

Not the target. Even the top of the band (0.40 tok/s) is 16x below 6.49. Not a change to
the resident-copy question (round 29 refuted it against a 0.40 GB/s USB volume), not a
change to the 1,188 single-kernel command buffers of the non-expert path, and not a claim
that 2.5 s is the floor: the fully resident compute floor measured in round 28's 8-token
frame is 1.27 s/token, and this round only removes a host call that sits in front of it.
