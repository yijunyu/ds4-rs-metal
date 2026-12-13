# Round 32 - pin the whole expert set instead of four tokens of it

Written 2026-12-13, before the edit and before any KPI run.

Round 31 moved the prefetch off the critical path and paid for it in the wait:
the host side fell to 0.236-0.264 s/token (round 30: 3.7, round 29: 2.08) and
`advises` equalled the misses exactly, so the queue never dropped a hint - but
the command-buffer wait rose to 3.38-3.88 s/token and the step only reached
4,019.54 ms. The decomposition now closes arithmetically:

| term | per token | source |
|---|---|---|
| compute | **1.25 s** | the warm 4-token frame stepped at 1,248.92 ms with a hot page cache (round 28's warm frame: 1,270.05 ms) |
| stall | **2.53 s** | wait 3.78 s minus the 1.25 s of compute, at **292 misses/token** |
| host | 0.24 s | the prefetch thread's `try_send` |

So a miss costs **8.7 ms** of stall on 10.5 MB, and the step is a function of the
miss count. 23.8% of the 384 draws per token hit the cache, and the cache holds
exactly 384 slots - one token's worth. The cache is a global LRU keyed
`(layer, expert)` over the model's own mmap, bound with
`new_buffer_with_bytes_no_copy`, so a hit reuses a Metal buffer whose pages are
already resident and a miss creates a new one over a fresh slice.

There are 32 layers x 96 experts = **3,072 distinct keys**, so the whole set is
31 GB of *already-mapped, never-copied* file pages. Round 29 tried to buy that
residency by copying and was refuted (0.17 GB/s against a 0.40 GB/s USB
volume); the no-copy binding is the same residency without the copy, because the
bytes are already in the mapping and Metal only needs to wrap them. A cache
sized above 3,072 keys therefore never evicts, and every draw after the first
touch of an expert is a hit.

## The round

1. `INKLING_EXPERT_CACHE=4096` (the cap is already an env knob) so the LRU can
   hold all 3,072 keys and never evicts.
2. Count evictions and report them in the decode stats, because the record has
   to distinguish "the cap was still too small" from "reuse is not recency".
3. Nothing else moves: same no-copy binding, same prefetch thread, same
   per-layer command buffer, same residency sampler.

## Predictions, with the witness that decides each

P1. **Correctness unchanged.** Probe rel <= 5e-5, cosine >= 0.999999, argmax
     equal at all twelve positions; the 1,150-row window comparison at global
     rel <= 5e-6; the 4-token frame returns the identical four tokens.

P2. **The misses fall and the step falls with them**: hit rate **55-70% in the
     first measured run and 70-85% in the next two** (the one process serves
     warm-up + three requests, so the cache fills), 90-140 misses per token,
     median step **2.2-2.9 s**, i.e. **0.35-0.45 tok/s**. Witness: the decode
     stats line's hits/misses/evictions and the reader's three steps.

P3. **Every request stays inside 3,600 s** (prefill ~1,700-1,900 s + 128 x <= 3 s),
     and **no evictions** in any measured run.

P4. **Pinning 31 GB does not starve the page cache**: residency stays >= 80% and
     prefill does not regress beyond the 1,642-1,884 s band rounds 30-31 showed.

## Falsifiers

- F1: hit rate < 40% - the 23.8% overlap is concentration (the same experts
  recur regardless of history), not recency, so capacity is not the lever and
  the next one is the router's top-k, not the cache.
- F2: step >= 3.6 s with hit >= 60% - the stall is not proportional to the miss
  count, so the 8.7 ms/miss model is wrong and buffer creation or page-table
  setup dominates a miss rather than the bytes.
- F3: reader exit 3, a Metal allocation failure, or a request over 3,600 s.
- F4: hit >= 90% and step <= 1.9 s - the band is refuted low.
- F5: residency < 60% and prefill > 2,100 s - the 31 GB of pinned pages
  displaced the page cache the prefill reads through; the memory policy, not the
  mechanism, is wrong.

## What this round does not claim

Not the target: the top of the band (0.45 tok/s) is 14x below 6.49, and even a
100% hit rate cannot go below the 1.25 s compute floor plus the 0.24 s host term
(0.67 tok/s) with the 1,188 single-kernel command buffers of the non-expert path
unchanged. Not a change to the volume's 0.40 GB/s, and not a claim that pinned
pages make the drive faster - the claim is only that the drive is asked for
fewer bytes.
