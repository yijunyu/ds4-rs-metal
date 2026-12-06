# v41-prefill round 28 -- prediction (written before measuring, 2026-12-06)

The v4 contract's gate. `F_NOCACHE` on the expert-read descriptor, together with
`DS4_EXPERT_MADVISE=0`.

## Why these two together and never apart

With madvise ON the device I/O goes through the **mmap**, so `F_NOCACHE` on the
file descriptor is irrelevant and measuring it alone would return nothing --
and I would have recorded candidate (b) as eliminated on a vacuous arm. Round
27 moving the I/O into `pread` is what makes `F_NOCACHE` able to act at all.
One variable at a time is right only when the variables are independent.

## What is left to explain, and what is no longer

After round 27 the benchmark and the engine differ in exactly ONE named way.
Same device, same 4.46 MB block, same access pattern, and now the same
concurrency:

| | benchmark | engine |
|---|---|---|
| rate | 638-740 MB/s | **490 MB/s** |
| `F_NOCACHE` | yes | **no** |
| fd per thread | yes | shared |

**Candidate (c) narrow is largely refuted and I am withdrawing it as the rival.**
A lock held for the DURATION of each I/O would pin effective concurrency near 1.
Round 27 measured **7.4**. Reads do overlap, so the simplest reading is that the
device saturates at 490 MB/s through the page cache, not that a lock serialises
it. The shared descriptor survives only as a possible partial cap, not as an
explanation of the whole gap.

So the claim under test: streaming 148 GB through a 137 GB page cache costs
continuous eviction work, and that work is the 25-35% between 490 and 638-740.

## Design

`fcntl(fd, F_NOCACHE, 1)` on each descriptor in `GGUF_SRC` at registration,
behind `DS4_EXPERT_NOCACHE` (default 0, so nothing changes unless set). Run with
`DS4_EXPERT_MADVISE=0 DS4_EXPERT_NOCACHE=1` on the KPI, one arm against the
six-reading family (254.7 / 259.9 / 261.2 / 263.3 / 264.5 / 266.0, mean 261.6,
+-2.2%).

## Prediction

CHANGE round: magnitude and delta are both CHANGES.

- metric: KPI. direction UP. magnitude **+75**, realised band +35 to +115.
- derivation: 490 -> 638-740 MB/s puts one 148.77 GB pass at 201-233 s against
  today's 299.9 s, so prefill goes 291.5 -> 197-228 ms/token and the KPI 264.5 ->
  ~328-359. The band's floor is deliberately below the 324 target, because a
  partial recovery is the likeliest outcome and must not be scored as failure.
- **mechanism canary, pre-registered:** mean per-read bandwidth must RISE from
  the 60-72 MB/s that round 27 measured on the pure first pass. If the KPI
  improves while per-read bandwidth stays at 60-72, the gain is not from faster
  reads and this explanation is wrong even though the number moved.
- **gate semantics, per the v4 contract:** this round decides whether the 324
  target survives. Over 600 MB/s on the engine's own path keeps it; otherwise the
  target becomes the demonstrated floor of 265 and the campaign closes as
  device-bound. Either outcome is a result; only an inconclusive arm is not.
- falsifiers:
  - KPI inside +-2.2% of 261.6: the page cache costs nothing on this path, the
    whole 638-740 vs 490 gap belongs to the per-thread descriptor or to something
    unnamed, and the gate fails.
  - KPI REGRESSES past -2.2%: `F_NOCACHE` removes readahead the device was
    benefiting from. Note round 27 already measured demand faulting a cold window
    at 273-278 MB/s against madvise's 560, so losing kernel readahead is a real
    mechanism for a regression, not a hedge.
  - generated text changes by a byte: correctness stop.
  - `declined` leaves 0, or `taken` stops matching 3 x experts x layers: the arm
    disarmed the path it means to measure and is INVALID, not negative.
- not claimed: that `F_NOCACHE` is the right production default. A gain here
  would be measured on a 1019-token cold prefill; a workload that re-reads
  experts within RAM reach could lose from it, and round 26 measured a 3.22x
  re-read factor once decode is included.

---

## AMENDED 2026-12-06, before measuring: the flag bundles TWO changes

No code was needed for the lever itself -- `arm_uncached` already exists at both
`GGUF_SRC` registration sites behind `DS4_SLAB_NOCACHE=1`, default off, with
armed/failed counters. But reading it changed what this round can claim:

    libc::fcntl(fd, libc::F_NOCACHE, 1) == 0 && libc::fcntl(fd, libc::F_RDAHEAD, 0) == 0

It also sets **`F_RDAHEAD 0`, disabling kernel readahead.** My benchmark's
638-740 MB/s used `F_NOCACHE` ALONE and kept readahead. And round 27 already
measured what losing readahead costs: demand faulting a cold window runs at
273-278 MB/s against madvise's 560.

So the flag couples two changes pulling in OPPOSITE directions. The attribution
limit must be stated before the measurement, not after it:

- **a null or negative result cannot distinguish `F_NOCACHE` from the readahead
  disable.** It would refute the BUNDLE, not candidate (b). Separating them needs
  a second arm that sets `F_NOCACHE` without touching `F_RDAHEAD`, which is a
  code change this round does not make.
- a positive result is attributable to the bundle and is enough for the gate,
  since the gate asks whether over 600 MB/s is reachable on the engine's path at
  all, not which of the two does it.

The magnitude stays **+75**, band +35 to +115, because the derivation rests on
the 638-740 target rate rather than on which flag gets there. But the regression
falsifier is now the LIKELIEST single outcome rather than a hedge, and it is
pre-registered as such.

### Proof it fired

`nocache_stats()` exists on the bridge and nothing prints it on the served path
-- the same shape that cost round 23 an entire round. So the armed/failed
counters are folded into the periodic `expert reads` line, a report site proven
to print in rounds 26 and 27. **The arm is INVALID unless `armed > 0`**, and an
`armed=0 failed>0` reading means the fcntl was refused rather than the lever
being ineffective.
