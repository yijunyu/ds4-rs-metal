# Round 61 - fill the expert tier during prefill, and let the decode evict it

Written 2026-12-15, before the code change and before any measurement.

Numbered 61: 60 is recorded (`299af99`), and no prediction file above 60 exists.

## What round 60 measured

Steps 4,371.94 / 885.58 / 967.91 ms, median 967.91 = **1.033 tok/s**, up from
0.881. The two warm runs are the campaign's fastest decodes. The three runs
differ in exactly one observable:

| | run 1 | run 2 | run 3 |
|---|---:|---:|---:|
| step | 4,371.94 | 885.58 | 967.91 |
| expert hits | 85.1% | 100.0% | 100.0% |
| expert misses | 7,342 | 0 | 0 |
| evictions | 7,341 | 0 | 0 |
| pinned | 76.7 GB | 76.7 GB | 76.7 GB |
| CB wait / 128 tok | 253.9 s | 93.1 s | 99.1 s |

So the measured run that decides the median is the one that is still **filling
the tier**. That fill is not decode work: it is 40 GB of expert slices read from
the model volume because the pin tier is populated only on the decode hit path
(`inkling2_session.rs`, the `pinned` miss arm). The prefill already reads those
slices - `prefill_reads` is 13,393 per prefill, about 73 GB - but its path goes
`raw_expert()` then `bind_slice()` and never touches the tier.

## The change

1. **A shared `pin_materialise()`** that owns the copy into anonymous memory, the
   `mlock` when the wire budget allows, and the map insert. The decode's inline
   block becomes a call to it.
2. **Prefill population, under its own budget.** `INKLING_PREFILL_PIN_GB`, 0 by
   default and set to 55 GB for the run, admits a prefill slice into the tier
   only while the prefill share is under that budget, so the decode always has
   the remainder of `INKLING_EXPERT_PIN_GB` (25 GB) to admit into.
3. **LRU eviction in the tier**, which it has never had. When a decode insert no
   longer fits, the oldest entry is dropped (and `munlock`ed if wired), so the
   prefill's entries are reclaimable by the decode and the two warm runs cannot
   be made worse by the prefill filling the budget.
4. The stat line gains `prefill-pinned GB` and `tier evictions`, so the overlap
   between the prefill's set and the decode's is readable rather than inferred.

## Predictions, with the witness that decides each

P1. **The prefill admits 45-58 GB** of its 73 GB of slices under the 55 GB
    budget, and the stat line shows it. Witness: `prefill-pinned GB`.

P2. **The decode's first measured run misses on well under 7,342 slices**,
    because a prefill over the same 1,135-token fixture draws most of the same
    experts: predicted **1,000-4,000 misses**, and the seen set at the end of the
    run is the same 76.7 GB. Witness: the per-run expert line and `tier
    evictions` > 0.

P3. **Run 1 falls from 4,371.94 ms to 1,400-3,200 ms** in proportion to the
    overlap (each avoided miss is ~5.47 MB of volume read plus its page-cache
    damage). Witness: steps.

P4. **The KPI is 1.03-1.13**: the median is `max(run 1, 885.58)` once run 1 is
    below run 3, so the round pays only if the overlap is high. If run 1 stays
    above 967.91 the median does not move and the round says so.

P5. **The two warm runs do not regress**: 885-1,000 ms, 0 misses, 0 evictions in
    runs 2 and 3, because the eviction path only runs when an insert does not
    fit and runs 2 and 3 insert nothing.

## Falsifiers

- F1: the prefill admits < 10 GB. Then the budget plumbing is wrong and the
  measurement is void, not a result.
- F2: run 1 still misses ~7,342 slices. Then the prefill's expert set and the
  decode's are disjoint, which is itself the finding: the tier must be sized for
  the decode and the prefill cannot warm it.
- F3: a warm run regresses past 1,100 ms or misses. Then eviction is dropping
  entries the warm runs need and the tier is thrashing.

## What this round can and cannot decide

It can move the median by up to 7.5% (967.91 -> 885.58) if the prefill's set
covers the decode's, and it settles whether the two sets overlap.

It cannot touch the two structural terms that dominate a warm token: 774 ms of
command-buffer wait and 194 ms of host time, over 1,236 command buffers. Those
need the per-layer chains to stop committing per kernel, which is the round
after this one.
