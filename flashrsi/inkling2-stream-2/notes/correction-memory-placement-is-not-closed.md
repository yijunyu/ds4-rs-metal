# Correction: memory placement is NOT closed, and it is the larger of the two factors

Records only. No measurement, no round claimed, no code changed. Written
2026-12-14, after reading round 48's prediction and before its reader lands.

## What I got wrong

Round 47's record and commit message say that with the kernel (round 45), the
address space (round 45), the binding and page alignment (round 47) and page
residency (`notes/residency-is-neither-the-mechanism-nor-a-valid-instrument`)
all closed, **"every named candidate for the engine's 6-8x is now closed"** and
what remains is structural - dispatch count, `situ_pair`, allocation churn.

That is wrong on the residency half, and the error is in my own reasoning rather
than in the data. My note showed that `sampled_resident_pages` measures a
mapping the warm path has stopped using, so the recorded `residency_pct` is an
**uninformative** instrument. From "the instrument cannot support the
hypothesis" I then wrote as if the hypothesis were refuted. An uninformative
instrument leaves a hypothesis **unmeasured**, not closed, and I should have
written that.

## The evidence I walked past

Round 48's prediction reads round 44's own record for the same 24 kernels at
different byte sources. The figures are in `sim.json` entry 19 and I verified
each one there:

| table | `expert_encoder` ms per command buffer | implied GB/s |
|---|---:|---:|
| `cold_table_run1` | 29.961 | 0.32 |
| `warm_tables.run2` | 17.167 | 4.45 |
| `warm_tables.run3` | 12.446 | 6.13 |
| `warmup_table_1token` | **4.647** | **16.4** |

4.647 ms per buffer over 48 buffers is 223 ms for the token's 384 draws of
9.54 MB = 3.663 GB, i.e. **16.4 GB/s** - 2.7 to 3.7x better than the same
kernels on the same shapes in the warm runs. The engine's own expert row moves
by that factor **with nothing but where the bytes live**, which is precisely the
memory-placement effect I called closed.

## Two corrections to how that row should be read

1. **It is the one-token warm-up, not run 1's decode.** Round 48's prediction
   labels the 4.65 ms row "run 1's decode, tier still empty"; in the record it is
   `warmup_table_1token`. That matters because the warm-up is a **single token**:
   48 buffers for the expert row, with no averaging across tokens, while the
   warm rows average 6,144.
2. **The warm-up's other rows went the other way.** `q6_ms_per_buffer` is 13.21
   there against 2.806 warm, and q8 is 3.628 against 0.960 - 3.8 to 4.7x
   *slower*. So the warm-up was not simply an uncontended machine; only the
   expert row improved. That asymmetry is itself evidence that the expert row is
   bound by something the dense rows are not, and it survives the single-token
   caveat.

Round 43 records the warm-up at `misses: 384, pinned_gb: 3.8`: every draw was a
miss and the tier held 3.8 GB, against 69.0 GB in the warm runs. So the
comparison may be "page cache against pinned tier" as round 48 reads it, or
"3.8 GB pinned against 69.0 GB pinned" - a fresh copy is also what a miss
materialises. **Both readings are the same conclusion**: the cost grows with how
much anonymous memory the tier holds, on a host sitting at 25.1 of 26.6 GB of
swap with 1,543 MB free.

## The decomposition this gives

Three measurements of the same 24 kernels, now in one frame:

| where the kernels ran | GB/s | notes |
|---|---:|---|
| `expert_matvec_bench`, resident Shared, 8 dispatches per buffer | 36.1-37.6 | round 45 and round 47, four bindings within 1.0% |
| engine, warm-up token, 3.8 GB pinned | 16.4 | 48 buffers, one token |
| engine, warm runs, 69.0 GB pinned | 4.45-6.13 | 6,144 buffers |

The engine's 5.9-8.2x against the bench therefore factors into roughly
**2.3x structural** (37 -> 16.4: 24 dispatches rather than 8, eight of them a
nine-threadgroup `situ_pair` behind a full barrier, and whatever else the
bench's shape does not reproduce) and **2.7-3.7x memory placement**
(16.4 -> 4.45-6.13). The second factor is the larger one and it is round 48's
subject, not mine.

## What this does to my next round

The dispatch-shape decomposition I was about to write as round 48 is still
worth doing - it is the only way to split the 2.3x - but it is now clearly the
*smaller* half, it must be numbered 49, and it should be measured against
16.4 GB/s rather than against 4.45-6.13, because the engine arm it is trying to
explain is the warm-up's, not the pinned warm runs'.
