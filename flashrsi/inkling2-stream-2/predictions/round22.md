# Round 22 - the expert cache: reuse the bytes a prefill re-reads

Written 2026-12-12, before the edit and the measurement. Round 21 measured the
prefill at **3856.8 ms/token** on a 350-token frame against **2.07 s/token** on
an 8-token frame, and the protocol's arithmetic then said 5412 s against the
3600 s budget. The cause is the expert read: each token, each layer, eight
experts' bytes are pulled again - 350 x 48 x 8 x ~12.4 MB = 1.67 TB for that
prefill, which is why the rate lands near the drive's 0.34 GB/s rather than the
GPU's cost.

## The round

Add an exact expert-buffer cache to the decode session: a `(layer, expert)`
entry holding the two quantised buffers (gate-up and down) and their types,
with an LRU bound (`INKLING_EXPERT_CACHE`, default 384 entries ≈ one token's
worth of draws ≈ 4.8 GB). A hit reuses the same bytes in a GPU buffer; a miss
creates the buffers as today. The cache is exact by construction - same bytes,
same kernels - so the only question is the hit rate.

## Predictions, with the witness that decides each

P1. **The cache is transparent.** The 8-token chat frame's completion and
`step(engine)` are unchanged (`<|message_model|><|content_thinking|>The user`,
~8-9 s/token), because the bytes and the kernels are unchanged. Witness: the
served response and profile on the same frame, and the probe's 8-position
served-session comparison still inside the round-20 bands.

P2. **The cache cuts the 350-token prefill to <= 2.9 s/token** (from 3.857),
i.e. at least a 25% hit rate. Basis: adjacent prose tokens route to overlapping
expert sets, and the cache holds one token's full draw (384 entries); a 25% hit
removes 25% of the 1.67 TB. A hit rate under 25% makes P2 fail and says the
token-major order defeats any one-token-deep cache - which would make the
layer-major prefill (round 19's prediction) the only path, and this round would
report that.

P3. **The protocol arithmetic with the measured rate.** At P2's 2.9 s/token the
1135-token prefill is 3292 s and the 128 steps are 1034 s: 4326 s, still above
3600 s. No window lift and no cache of this depth makes the reader runnable;
if P2 lands under 2.26 s/token the total fits, and the round says so.

P4. **The KPI stays 0.000.** No protocol run this round: the window guard still
refuses 1135 > 1024.

## Falsifiers

- F1: the 8-token completion or the served-session comparison changes - the
  cache is not transparent and the round stops at that defect.
- F2: the 350-token prefill rate improves by less than 5% - the cache does not
  pay; the round reports the hit rate that did not pay.
- F3: a fault or OOM under the 4.8 GB bound - the capacity is too large for
  this host and the round reports the working set instead.

## What this round does not claim

Not a KPI, not a window lift, and not the layer-major prefill. It measures
whether the cheapest possible I/O cut (reuse the bytes within one token-depth)
is enough; if it is not, the next round's design is fixed by that number.
