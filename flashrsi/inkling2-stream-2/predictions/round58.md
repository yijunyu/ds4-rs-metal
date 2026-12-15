# Round 58 - measure the tier's own residency instead of fabricating pressure

Written 2026-12-15, before the measurement. This replaces the bench-side plan
that was standing under this number, and the reason is in the first section.

## Why the 170 GB bench was dropped before it ran

The round as first written held a 100 GB ballast beside a 70 GB pool: 170 GB of
footprint on a 128 GB host whose 26.6 GB of swap is already 25.8 GB used. Two
things are wrong with it. It would very likely wedge the host for everything
else running on it - the parallel session included - and round 56 already showed
that filling RAM does **not** put a pool into the compressor: at 105.5 GB of RSS
and 56 MB of free pages the compressor held **0.37 GB**, because the pressure was
absorbed by evicting file-backed pages. A bigger ballast would repeat that at
greater risk.

There is a cheaper instrument and it tests the actual claim. Round 55 reported
**15.7% of sampled tier pages OS-resident** and read it as the tier's residency.
It is not: the sample is taken from `raw_expert(...)`, i.e. the **model file's**
mmap'd slice, before the pin-tier lookup. So the campaign's central mechanism
claim - "the tier is 84% compressed, and every compressed page costs a
decompression inside the command buffer's wait" - has never been measured at
all. One engine run measures it, because the tier's buffers are right there.

## What the round does

Two changes to `inkling2_session.rs`, both VM-level and neither on the data path:

1. **Probe.** On a pin-tier hit, `mincore` six pages of each of the entry's two
   Metal buffers and accumulate residency separately for wired and unwired
   entries. Wired entries are the control inside the same run.
2. **Lever.** `INKLING_WIRE_GB` calls `mlock` on each entry's two buffers as the
   tier is materialised, until the budget is spent. `mlock` is the only way to
   make an anonymous page neither swappable nor compressible. A pre-test at
   01:26Z wired 60 GB anonymous in 3.66 s (rc 0, 100% resident by `mincore`), so
   the syscall is available at this size on this host.

The run: the frozen reader unchanged, `--runs 3`, with round 55's environment
(`INKLING_EXPERT_PIN_GB=80 INKLING_EXPERT_CACHE=0 INKLING_SITE_STATS=decode
INKLING_EXPERT_STATS=1`) plus `INKLING_WIRE_GB=60`. The tier is 74.5 GB, so 60 GB
is wired and ~14.5 GB stays loose - a within-run contrast rather than a second
two-hour run.

## Predictions, with the witness that decides each

P1. **Unwired tier entries are 20-60% OS-resident at draw time.** The tier is
    75 GB of anonymous memory competing with a prefill that has just paged 126 GB
    of model file; round 55's compressor held 75.5 GB physical for 122 GB
    logical. Witness: `tier pages OS-resident ... % of N unwired`.

P2. **Wired entries are >= 95% resident and `mlock` succeeds for >= 55 of the
    60 GB budget** with at most a handful of failures. Witness: the wired
    percentage and the `mlock failures` count.

P3. **The expert encoder falls from 13.197-19.694 ms to <= 8.0 ms per command
    buffer**, i.e. the 4.83 ms of the 3.8 GB tier is approached from 13-20.
    Witness: the `expert_matvec_iq2xxs_s8` row of `INKLING_SITE_STATS=decode`.

P4. **The KPI rises above 0.486**: per-token step median 1,250-1,800 ms, i.e.
    0.55-0.80 tok/s. 77 expert command buffers a token at 8 ms instead of 15
    saves ~540 ms of a ~2,058 ms token. Witness: the reader's median step.

P5. **No numeric change.** `mlock` cannot alter a value; the run must exit 0 and
    the 128-token output must be byte-identical to round 55's. Witness: the
    reader's exit code and its per-run output.

## Falsifiers

- F1: unwired tier entries come back >= 90% resident. Then the tier is not being
  compressed, the 15.7% was only ever about file pages, and the expert row's
  4-6x is the engine's own dispatch structure (16 dispatches per expert command
  buffer at 4.77 MB each) - which the next round builds and times directly.
- F2: wired >= 95% resident and the expert row stays >= 12 ms. Same conclusion
  as F1, reached from the other side: residency is not what sets the rate.
- F3: `mlock` fails for most of the budget (wired < 20 GB, failures climbing).
  The lever is unavailable on this host and the round reports that instead of a
  rate.
- F4: the reader exits non-zero, the server is killed, or the run does not finish
  inside the lease. The round is void and says so.

## What this round can and cannot decide

It can decide whether the tier is compressed, and whether compression is what
the expert encoder is paying. If P3 and P4 hold, this is the first lever since
round 40 to move the KPI, and the next round wires the rest and re-measures.

It cannot reach 6.49. At the bench's best rate, 9.167 GB/token is 4.10 tok/s;
6.49 needs 59.5 GB/s, and no run of this kernel at any size has shown more than
60 GB/s for a 5.47 MB slice, let alone for a 190 GB stream. What this round can
do is close the gap between the engine's 4-6 GB/s and the ~24 GB/s the bench
still shows under a 105 GB footprint.
