# Round 49 - a tier hit is not a resident page: measure the pinned set's own residency

Written 2026-12-14, before the code change and before any measurement.

Numbered 49: a parallel session in this worktree holds round 48 and its reader is
on the device.

## The challenge this round comes from

The operator put it directly: **4.97-5.78 GB/s is between SSD and memory, not
memory** - and if the model can be largely pinned in RAM by selecting what to
keep resident, as Strata and mlx_serve do, the optimisation pressure drops.

The records support that reading, and they do so without a new measurement.

## The argument from the existing records

1. **The warm decode is not reading the model file.** Round 43's warm runs record
   `hits: 49152, misses: 0, slice_reads: 0`. The recorded rates for every path
   that reaches the model file are 0.3-0.4 GB/s (cold volume read), 161 MB/s
   (host readahead, round 43) and 88 MB/s (GPU page faults, round 43). The
   achieved 4.97-5.78 GB/s is more than an order of magnitude above all of them,
   so whatever the warm decode is waiting on, it is not that file.

2. **`hits` counts hash-map lookups, not resident pages.** The expert tier's hit
   counter increments on `r.pin.borrow().map.get(&key)`. Nothing in the engine
   has ever asked whether the bytes behind that key are in physical memory.
   Round 44's environment records `free_mb: 1543` and `swap_used_gb: 25.1` of
   26.6. **A hit whose pages are in the swap file is a disk read that the
   instrument reports as a hit.**

3. **The tier is deliberately anonymous, which makes it swappable rather than
   droppable.** `inkling2_session.rs` at the materialisation site says: "Round
   36: materialise the slice into anonymous memory on its first draw, while the
   budget lasts. Owned bytes cannot be evicted by the file cache, so every later
   draw of this key costs no read at all." That was the right trade when the
   file cache was the competitor. Anonymous pages go to **swap**; clean
   file-backed pages are **dropped and re-read**. With swap at 25.1 of 26.6 GB,
   the trade has inverted.

4. **The dense weights behave the same way and have no tier at all.** `mk()`
   (line 466) binds all six attention projections once at session open with
   `new_buffer_with_data` - 5.318 GB of resident anonymous Shared, no mmap, no
   tier, no page cache. They run at 9.2-11.4 GB/s against the bench's 37.6.
   Anonymous memory under pressure is the one mechanism common to both the
   expert row and the dense rows, which is what
   `notes/replan-the-denominator-and-the-kpi-set.md` could not explain.

5. **The decode working set fits; the prefill does not.** From the records,
   `per_expert = 3,848,601,600 / (48 x 8) = 10,022,400 B`:

   | working set | slices | GB |
   |---|---:|---:|
   | decode, distinct experts (round 41: 6,945 misses / 6,944 evictions; round 43: 384 warm-up + 6,561 run 1) | 6,945 | 69.6 |
   | dense weights, bound once | - | 5.3 |
   | **decode total** | | **74.9** |
   | one prefill request (round 43: `prefill_slices_per_request`) | 13,232 | 132.6 |
   | **decode + prefill** | | **207.5** |

   74.9 GB fits a 128 GB host with 53 GB to spare, and the decode touches only
   **37.7%** of the 184.7 GB expert pool. 207.5 GB does not fit, and the 132.6 GB
   that breaks it belongs to the prefill - which the KPI cannot see.

## The change

An instrument and nothing else. No kernel, no dispatch, no policy.

- `pin_resident_pct`: `mincore` over the pinned tier's **own** Metal buffers -
  every page of each `contents()` range, not a sample, not the model mmap -
  reported per request beside the existing hit and miss counters. `mincore`
  reports resident and excludes compressed pages, which is exactly the
  distinction the hit counter cannot make.
- `dense_resident_pct`: the same over the six `SessionProj` buffers and
  `output.weight`, so the 5.318 GB that has no tier is measured on the same
  footing.
- Both printed on the existing `INKLING_EXPERT_STATS` line. Opt-in stays opt-in;
  the measured path is unchanged when the variable is unset.

This is an **instrument round**: it makes no KPI claim and the KPI carries at
round 43's 0.491, per the methodology rule the replan proposes.

## Predictions, with the witness that decides each

P1. **A hit is not a resident page.** `pin_resident_pct` for the warm request is
    **40-75%** while hits are 100% and misses 0. Witness: the printed figure
    beside `hits: 49152, misses: 0`.

P2. **The missing fraction accounts for the rate.** Resident bytes served at the
    bench's 37.6 GB/s and non-resident bytes at the internal volume's read rate
    reproduce the measured 4.97-5.78 GB/s to within 2x. Witness: the arithmetic
    `3.849 GB / ((f x 3.849 / 37.6) + ((1-f) x 3.849 / r))` against the measured
    expert row, with `f` from P1 and `r` the measured internal read rate.

P3. **The dense weights are in the same state.** `dense_resident_pct` is below
    95% in the warm request, which is why 5.318 GB of never-evicted,
    session-lifetime buffers run at 9.2-11.4 GB/s.

P4. **The instrument is cheap and does not perturb.** The whole-range `mincore`
    over 69 GB is 4.2 M pages at 16 KB; measured once per request, not per draw,
    so under 1 s per request and no change to the step beyond its own band.

## Falsifiers

- **F1**: `pin_resident_pct` >= 95% in the warm request. The tier is resident,
  swap is not the mechanism, the operator's reading is refuted, and the replan's
  three ceilings stand unmodified - in which case R50's offline sweeps are the
  right next step after all.
- **F2**: P1 holds but P3 fails (dense >= 95% while experts are low). Then the
  two rows have different causes and the dense gap still needs the occupancy
  explanation the replan gives it.
- **F3**: `mincore` refuses the Metal `contents()` range, or returns a figure
  that does not move between a 0 GB and an 80 GB budget. The instrument is
  invalid and is reported invalid rather than read.
- **F4**: the instrument costs more than 2 s per request or moves the step
  outside its 1.90-2.04 s band. It is then reported as perturbing and is made
  sampled rather than exhaustive.

## What this sets up, and is NOT claimed here

If P1 holds, the campaign's target moves from kernel rate to **resident-set
sizing**, and two levers follow, each cheap and neither claimed by this round:

- **Size the resident set below the swap threshold.** The decode needs 74.9 GB
  of a 128 GB host. Selecting what stays - the operator's "select certain layers
  to embed" - is an admission policy, not a kernel change: admit experts drawn
  during DECODE, refuse those drawn only during PREFILL, so the 132.6 GB prefill
  stream stops evicting the 74.9 GB the decode needs.
- **Make the spill path fast.** The model is on `/Volumes/Data`, which
  `diskutil` reports as `Protocol: USB, Device Location: External`, and the
  records put its cold read at 0.3-0.4 GB/s. The internal volume now has 42 GiB
  free after today's cleanup, and 242 GiB more is available from two
  byte-verified duplicates awaiting the operator's decision. A tier that spills
  to internal NVMe instead of USB changes the miss path by an order of
  magnitude, which is what makes a SMALLER tier viable.

Neither lever is measured by this round. This round only establishes whether a
tier hit is a resident page, which is the one quantity the whole argument turns
on and which 48 rounds have never measured.
