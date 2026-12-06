# v41-prefill: the 409 target is below the storage floor

A ceiling analysis, not a round. The campaign stopped at round 20 under its own
rule; this is the residue that says what a new contract should ask for.

## Geometry, read from the GGUF itself

    deepseek4.block_count        = 43
    deepseek4.expert_count       = 256
    deepseek4.expert_used_count  = 6
    deepseek4.expert_shared_count = 1
    file size                    = 156 004 658 080 bytes

Per-expert stride, from the engine's own two printed cache sizes (it prints the
real stride, so this is measured, not assumed):

    39.7 GB / (69 slots x 43 layers)  = 13.38 MB
    89.7 GB / (156 slots x 43 layers) = 13.37 MB

So the expert set is 256 x 43 x 13.37 MB = **147.1 GB**, i.e. 94.3% of the
156.0 GB file. That closes against the file size independently.

## A 1019-token prefill must touch essentially every expert

Top-6 of 256 per token, 1019 tokens = 6114 selections a layer. If routing were
uniform, the expected distinct count is 256 x (1 - (1 - 6/256)^1019), and
(250/256)^1019 = e^-24.2 ~ 3e-11. So the union is the full 256 for any plausible
routing skew. A shorter chunk touches fewer distinct experts per chunk, but the
sum over chunks is not smaller.

## Device bandwidth, measured two ways

The seeding phase is itself an instrument -- it reads bias-ranked experts and
fills slots -- and it gave two agreeing points:

    40.0 GB in  84.8 s  -> 472 MB/s   (round 18)
    89.7 GB in 185.9 s  -> 483 MB/s   (round 20)

Confirmed against the raw device, 2026-12-06, on the uncached tail past 138 GB
(the first ~136 GB of the file is in page cache after round 20, where `dd`
reports 3.7-9.0 GB/s and measures nothing but RAM):

    sequential, bs=16m, uncached tail   -> 951 and 958 MB/s
    24 x 13.4 MB scattered, F_NOCACHE   -> 638 MB/s

So: the T7 Shield gives 958 MB/s sequential and 638 MB/s for the expert-sized
scattered pattern, and the engine's seeding achieves 480 MB/s end-to-end, 75% of
the scattered raw rate.

## The arithmetic that closes the campaign

| rate | source | 147.1 GB takes |
|---|---|---|
| 480 MB/s | what seeding actually achieves | **306 s** |
| 638 MB/s | raw scattered device rate | **231 s** |
| 958 MB/s | raw sequential device rate | 154 s |
| 981 MB/s | what the 150 s gate REQUIRES | 150 s |

Observed prefill: 290 s at a 40 GB cache, 332 s at 90 GB; mean 311 s. Against
306 s predicted at the achieved rate, that is **1.6%**. The cache size moves it
+-7% around a number the model says should be invariant to it.

The 409 target means prefill <= 150 s, which needs 981 MB/s. That is ABOVE the
measured scattered rate and AT the sequential ceiling. Even perfect, cache-free,
perfectly sequential, zero-compute streaming of the expert set lands at 154 s --
over the gate -- and the real access pattern floors at 231 s.

**409 is unreachable on this storage at the SINGLE-STREAM device rate.** It is a
bandwidth wall of the same shape as the GLM-5.2 capacity wall, consistent with
the already-recorded finding that this KPI is disk-bound off USB.

> **NARROWED 2026-12-06, same day, on sight.** This section first read "by any
> engine change". That was over-strong, and over-strong in the direction that
> flattered its own conclusion: every rate here was measured with ONE reader,
> and issuing reads concurrently IS an engine change. Round 22 set out to test
> whether concurrency raises the device rate and FAILED to -- three designs, all
> void for caching, because on a 137 GB box holding a 156 GB file with another
> lane resident at 103 GB, any slice that can be confirmed cold is warmed by the
> act of confirming it. So the concurrent ceiling is UNKNOWN, not disproven, and
> every floor below is a single-stream floor. If concurrency reaches the ~1.05
> GB/s USB 3.2 Gen 2 wire, the floor becomes 142 s and the original 409 target
> is marginally reachable after all. Settling it needs a cold page cache on a
> quiet box, or the engine's own seeding phase re-issued with parallel readers --
> which is the cleaner experiment, because seeding is 85-186 s of pure I/O on the
> real path.

## What the campaign did achieve, in the same units

    baseline 556 ms/token = 566.6 s   = 1.85x the 306 s achieved-rate floor
    best     254.7 saved  = 307.0 s   = 1.00x
    floor at the raw scattered rate   = 231 s
    the target demands                = 150 s

The campaign has already taken 1.85x of the 3.78x the target implies. The
storage can give at most 1.33x more (307 -> 231 s), and the target needs 2.05x
more. So the residue is not another lever: it is that the target was set without
the storage floor.

## The one discriminating test still worth running

If prefill is bandwidth-bound and the expert cache saves nothing, prefill time is
INVARIANT to the cache size. Rounds 18 and 20 give two points (40 GB -> 290 s,
90 GB -> 332 s, both near 306). A third at the clamp floor (8 slots/layer, about
4.6 GB) should also land near 306 s.

- bandwidth-ceiling model: 8 GB reads ~306 s, like the others.
- residency-saves-streaming model: 8 GB is far WORSE, since almost nothing is
  pre-resident.

Those predictions are far apart, so one run settles it. If the ceiling model
holds, the ~90 GB of RAM currently spent on expert cache is dead weight on the
prefill path, which is a result the v41-mem residency campaign needs.

## Proposed new contract

Re-target to the storage floor rather than the 150 s gate: KPI unchanged
(ms/token saved off 556), target **+329** (231 s, the raw scattered rate), and a
declared stop that names the sequential rate as the absolute wall. A 150 s gate
belongs to a different contract -- one whose first action is moving the model off
USB, not editing the engine.

---

## CORRECTED 2026-12-06, same day, by round 26's instrument

Everything above divides prefill time by the expert set read ONCE -- 148.77 GB --
and concludes the storage cannot go faster. The byte count is wrong, and with it
every rate in this file that describes the ENGINE.

Measured: 106496 expert reads over 33024 distinct 4 MiB regions, re-read
**3.22x**, 442.00 GiB across two requests, so **~237 GB per prefill**, not
148.77 GB. The true device throughput is 237 GB / 300 s = **790 MB/s**, which is
ABOVE the 740 MB/s expert-pattern benchmark and 82% of the 958 MB/s sequential
rate.

So the device is close to saturated and the "480 MB/s, only 65% of the device
rate" gap that rounds 21-26 kept trying to explain **was an artefact of my own
arithmetic**. The four candidates -- the serial madvise, the page-cache transit,
the shared file descriptor, the `MTLBuffer` destination -- were explanations for
something that was not happening.

The file's central claim survives but changes meaning entirely. 150 s over
148.77 GB still needs 992 MB/s, above every measured rate, so the 150 s gate is
still out of reach ON ONE PASS. But the reachable move is no longer "make the
storage faster"; it is **stop asking it for 3.22 passes**.

And that resolves what this file could not: the **324 target IS the one-pass
target.** 324 corresponds to prefill ~201 s, which is 148.77 GB at 740 MB/s --
exactly one pass at the measured expert-pattern rate. The target was coherent
all along; what was missing was the knowledge that the engine currently takes
3.22 of them.

Round 20 is re-explained too. Raising the slot cache 69 -> 156 per layer should
have CUT re-reads and instead regressed 254.7 -> 223.1, because 90 GB of slots
plus the page cache do not fit in 137 GB. The direction is fewer passes, not
more slots.

Not established: that the passes can be collapsed. That depends on the engine's
chunking structure, which has not been read yet.

---

## The CORRECTION above is itself WRONG. Retracted 2026-12-06, same day.

It is left in place because the error is more instructive than the conclusion
was, and deleting it would hide that this file briefly told the campaign the
opposite of the truth.

The instrument's full series settles it. `distinct` tracks `reads` **1:1** up to
32768 and then saturates at **33024**, which is exactly 43 layers x 256 experts
x 3 tensors -- **one full pass**:

    reads   distinct  re-read
     4096     4095     1.00
    32768    32768     1.00   <- every read a first touch
    36864    33024     1.12   <- distinct saturates here, forever
   106496    33024     3.22

So **a prefill reads each expert region exactly once. There is no thrashing
within a prefill**, and the "stop asking for 3.22 passes" lever does not exist.

My error was a denominator: the run served TWO requests, the second with
`gen=128`, and **decode reads experts too**. I divided 442 GiB by two requests
and called all of it prefill. The accounting that actually fits:
106496 - 2x33024 = 40448 reads over 129 decode steps = 313 a step, against 774
if every top-6 expert missed, so a ~40% decode miss rate.

Per prefill it is therefore ~33024 reads x 4.46 MB = **~147 GB, one pass**, and
the throughput is 147 GB / 300 s = **490 MB/s**. The original figure in this
file was right, the gap against the device's 740 MB/s is REAL, and candidates
(a)-(d) are all back in play.

What survives, and it is worth the round: on a pass where every read is a FIRST
touch, the mean per-read rate is still 2237-4874 MB/s, three to six times the
device rate. **The bytes were already in RAM when `pread` ran, so the device I/O
is being done by the serial `madvise(MADV_WILLNEED)` loop that precedes it**, not
by the ~32 parallel readers. That makes candidate (a) the strongest of the four,
with a mechanism, and it makes the madvise-semantics probe -- which the previous
section declared pointless -- decisive again.

"324 is the one-pass target" also survives, and now means something sharper: the
engine ALREADY does one pass, so reaching 324 requires taking that single pass
from 490 to 740 MB/s, a 1.51x throughput gain. That is precisely what the four
candidates were about.
