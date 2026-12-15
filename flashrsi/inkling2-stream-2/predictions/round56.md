# Round 56 - the bench has never held a working set the compressor will touch

Written 2026-12-15, before the code change and before any measurement.

Numbered 56: 55 is recorded (`b65671d`), 54 and below are closed, and no
prediction file above 55 exists.

## What round 55 left standing

The warm decode does not read storage. With the tier full and 0 misses, 128
tokens moved **0.1 GB** off the model volume - 0.42 MB per token - and the
internal disk was quiet (median 0.9 MB/s). Yet 15.7% of the sampled tier pages
reported OS-resident, the compressor held **75.5 GB physical representing 122 GB
logical**, and 30.7 GB of swap was in use with 3,588 free pages.

The number that has to be explained: **the same kernel, over the same 76.31 MB
per command buffer, with 100% cache hits in both cases**, ran at

| tier | expert encoder | rate |
|---|---:|---:|
| 3.8 GB (warm-up token) | 4.830 ms | 15.8 GB/s |
| 74.9 GB (runs 1-3) | 13.197-19.694 ms | 3.9-5.8 GB/s |

and the offline bench that reports **35.89-38.30 GB/s** has never allocated more
than 1,401 MB (round 50's sweep stopped there). So the bench's rate is a
small-working-set rate, and the campaign has been comparing it to a 74.9 GB
working set for eleven rounds.

## The measurement

Round 50's sweep is extended from `N in {1..256}` (1.4 GB) to `N in
{1, 8, 16, 32, 64, 128, 256, 2048, 7308, 12788}` - 5.5 MB, 43.8 MB, 1.4 GB,
11.2 GB, 40.0 GB, 70.0 GB - same kernel, same SEL=8 dispatches per timed
command buffer, same reuse-distance logic, `reps=9`.

It runs **twice**, and the pair is the experiment:

- **A, no ballast**: the pool alone, up to 70 GB. A 70 GB pool fits in this
  host's 128 GB, so nothing forces the compressor to act.
- **B, 45 GB ballast**: the same sweep with a 45 GB anonymous block touched
  page by page and held for the whole run, so the total footprint is 115 GB -
  the engine's situation, where a 74.9 GB tier coexists with a 126 GB prefill's
  page cache and the KV state.

`INK_BALLAST_GB` selects the ballast. Nothing else differs between A and B.

## Predictions, with the witness that decides each

P1. **Without ballast every pool up to 70 GB stays at >= 25 GB/s.** A working
    set that fits is not a slow working set, and the compressor is only a
    mechanism when something forces it. Witness: arm A's GB/s column.

P2. **With 45 GB of ballast the 70 GB arm falls to 3.0-6.0 GB/s**, within 1.5x
    of the engine's 3.9-5.8, while arm A's 70 GB point stays above 25. Witness:
    the A/B pair at N=12788.

P3. **The ballast arm's small points stay fast**: N=1 and N=8 remain above
    30 GB/s, because the compressor takes the largest, least-recently-used
    allocation first and a 5.5-44 MB pool is neither. Witness: arm B's N=1/N=8
    rows against arm A's.

P4. **Correctness is unchanged at every N in both runs**: rel 0.000e0, cos
    1.000000000, no arm self-unstable. Every buffer holds the same bytes, so a
    compression effect must move the clock and not the values. Witness: the
    `agrees rel ... cos ...` column and the exit code.

P5. **The ballast run's compressor occupancy exceeds 40 GB physical** and free
    pages stay under 100 MB, i.e. the pressure is real and measured rather than
    assumed. Witness: `vm_stat` before and after each run.

## Falsifiers

- F1: the ballast arm's 70 GB point stays >= 20 GB/s. Then working-set pressure
  is not the mechanism, the engine's 3.9-5.8 GB/s is its own structure (24
  dispatches per expert command buffer, 8 scattered buffers per draw, a fresh
  binding per miss), and the next round goes there.
- F2: arm A's 70 GB point falls below 15 GB/s. Then the knee is the working set
  size alone and the ballast is unnecessary; the round reports where the knee is
  instead of the predicted 25.
- F3: Metal returns a nil buffer for a large pool, or the process is killed.
  Then the bench cannot reach the engine's scale and the only remaining route is
  an engine-side residency experiment (`mlock` on the tier).
- F4: any arm disagrees numerically or is self-unstable; that arm's timing is
  void, not a result.

## What this round can and cannot decide

It can decide whether the engine's 3.9-5.8 GB/s is a property of the kernel or
of the working set, which is the difference between a kernel campaign and a
capacity campaign. It cannot move the KPI: no engine code changes, and the KPI
carries from round 55's 0.486.

It also cannot rescue the target. 9.167 GB per token at the bench's 37.6 GB/s is
4.10 tok/s with free dispatch; 6.49 needs 59.5 GB/s, which is 1.6x the fastest
rate this host has ever shown for this kernel at any size. If P2 holds, the
honest ceiling on m1u is lower still.
