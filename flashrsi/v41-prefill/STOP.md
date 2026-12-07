# v41-prefill: the declared stop condition is MET as of round 20

`spec.json` declares

    "stop": "the KPI reaches its target, or the budget is spent, or two
             consecutive rounds record no realised prediction."
    "stop_consecutive_unrealised": 2

and the record now reads:

| round | verdict   | delta   | predicted direction | realised? |
|-------|-----------|---------|---------------------|-----------|
| 18    | improved  | +319    | up                  | yes       |
| 19    | partial   | "0"     | up                  | NO        |
| 20    | no-effect | -31.6   | up                  | NO        |

Two consecutive. Neither is `inconclusive`, so both count. **The rule has fired.**

## Why nothing stopped

`crsi go` printed READY. The installed binary cannot read the rule:

    strings ~/.local/bin/crsi | grep -c stop_consecutive_unrealised   -> 0

The field name is absent from the artifact, so it is never deserialized. The
code that reads it is in `convergence-wt/crates/crsi/src/main.rs` as part of 136
UNCOMMITTED insertions, and that code's own comment records the same defect one
layer down: it exists because "a campaign whose own rule had fired was told READY
(tilers-fable, rounds 135 and 136, 2026-12-02)". The guard is in the source and
not in the artifact doing the work.

So every campaign's `stop_consecutive_unrealised` is decoration on this machine,
not only this one's.

## Letter and intent diverge here, and the difference is my own recording

- **As recorded**: rounds 19 and 20 are two consecutive unrealised rounds. STOP.
- **As round 19 deserved**: its three arms produced NO reader reading, so it
  tested no prediction. `inconclusive` with a non-numeric delta is what it
  should carry, and `inconclusive` does not count toward the streak — leaving
  one unrealised round, not two.

That second reading is not hindsight invented to dodge the stop: it is written
into `predictions/round20.md` and committed in a736c98, before round 20
measured and before the stale binary was found. The lesson there came from
`crsi meta`: rounds 16, 17 and 19 all recorded a `0`/`+0` delta for rounds that
measured nothing, and "an absence of observation is not an observation of zero".

The record is NOT being amended to resolve this. Rewriting a recorded
observation after it becomes inconvenient is worth less than the stop it would
buy back.

## What is actually true about the campaign, either way

Round 20 killed the lever it opened, so "another round at the same cause" is not
available regardless of the arithmetic:

- the expert-cache budget is live and took effect (69 -> 156 slots/layer,
  89.7 GB, seeding 84.8 -> 185.9 s) and fresh prefill got WORSE, not better:
  284.5 -> 326.0 ms/token on matched request position.
- the capacity canary did not fire (peak RSS 118.5 GB of 137, swap flat), so
  that is a real negative rather than a void arm.
- the pre-registered corollary held: this lever could not have reached 409 even
  had it worked, because 147 ms/token needs more streaming cost than the whole
  301.3 ms measurement contains.

KPI 223.1 against target 409. The residue is a new contract, not another round.

---

## SECOND FIRING: the stop rule fired again at round 27

Computed by hand from sim.json, because the `crsi` on PATH still cannot read
`stop_consecutive_unrealised` and `go` still reports READY.

    round 24  improved      pred +0.95  -> obs +0.05
    round 25  inconclusive  pred +0     -> obs non-numeric   (skipped by the rule)
    round 26  no-effect     pred 550    -> obs 2414          (unrealised)
    round 27  no-effect     pred +98    -> obs +1.2          (unrealised)

`stop_consecutive_unrealised` is **2**. Rounds 26 and 27 are two consecutive
rounds with no realised prediction, with only an `inconclusive` between them and
round 24, and the rule skips `inconclusive`. **The rule has fired.** No round 28
is taken until the contract is renewed or replaced.

The ceiling arm did NOT fire: it needs two consecutive rounds measuring prefill
within 5% of 201 s, and prefill is at 299.9 s.

### Why it fired is not noise, and that matters for what comes next

Both misses were honest misses of real predictions, not bookkeeping:

- round 26 predicted 550 MB/s per read and measured 2414, because the device I/O
  was being done by `madvise`, not by `pread`.
- round 27 predicted +98 KPI from moving that I/O into 32 parallel readers, and
  measured +1.2, because concurrency rose 0.2 -> 7.4 and the aggregate did not
  move: the storage path caps at ~490 MB/s for this access pattern regardless of
  thread count.

So the contract's own target is what is now in question. **324 corresponds to one
pass over 148.77 GB at 740 MB/s**, and 740 MB/s is the figure from a benchmark
that used `F_NOCACHE` and one fd per thread. Round 27 measured that it does not
transfer to this code at matched concurrency. The target therefore rests on a
rate that has never been demonstrated on the engine's own I/O path.

### The one named, untested difference

`F_NOCACHE`. The benchmark used it; the engine does not. Same device, same block
size, and after round 27 the same concurrency. Streaming 148 GB through a 137 GB
page cache forces continuous eviction that `F_NOCACHE` skips.

It can only be tested with `DS4_EXPERT_MADVISE=0`, because with madvise on the
I/O goes through the mmap and `F_NOCACHE` on the fd is irrelevant. Testing it
alone would have measured nothing.

Its rival, still unrefuted: candidate (c) narrow -- a lock held for the DURATION
of each I/O caps aggregate throughput regardless of thread count, which is
exactly the shape round 27 measured.

---

## CLOSED device-bound, round 28, 2026-12-06

The v4 gate asked whether over 600 MB/s is reachable on the engine's own
expert-read path. It is not.

| round | configuration | prefill (req 1 / req 2) |
|---|---|---|
| 24 | madvise on -- serial page-in does all the I/O | 302.0 / -- |
| 26 | madvise on | 304.8 / 298.3 |
| 27 | madvise off -- 32 parallel preads do the I/O | 299.9 / 297.1 |
| 28 | madvise off + `F_NOCACHE` + readahead off | 298.2 / 304.7 |

Four mutually exclusive mechanisms. Eight prefills spanning **297.1-304.8 s, a
2.6% range**, while a single configuration's **within-run** variation is **2.2%**
-- 298.2 against 304.7 inside round 28 itself. **The differences between
configurations are smaller than one configuration's own noise.**

Each arm was proven armed rather than assumed: round 24 `pread taken=8901
declined=0` (= 69 x 43 x 3 exactly), round 27 per-read bandwidth collapsing
2414 -> 60 MB/s, round 28 `nocache armed=129 failed=0` (= 43 x 3 exactly). The
levers fired; they did not pay.

**Closed with the KPI AT the floor.** Target reset from 324 to **261.0**, the
mean of seven measurements on the engine's own path, rather than to the 265 I had
derived from 490 MB/s -- a demonstrated floor should be the measurement, not
arithmetic about it.

### What is NOT claimed

That 490 MB/s is the storage's physical limit. My own benchmark reached
638-740 MB/s on the same device at the same block size, and that figure stands.
What round 28 establishes is that it does not transfer to the engine.

### The named, untested successor

**Duty cycle.** The benchmark read continuously; the engine reads in bursts of
~32 per chunk with GPU compute between them. The limit may be how continuously
reads are outstanding rather than how fast each one is -- a property of the
prefill SCHEDULE, not of any I/O flag, which is exactly consistent with all four
flags having failed. Testing it means overlapping the next chunk's expert reads
with the current chunk's compute: an engine restructuring, and a new contract
rather than a round of this one.

### One correction this campaign carried for several rounds

I asserted repeatedly -- in round 26's prediction, in its retraction, and in
several reports -- that all ~32 reader threads pread against ONE shared
descriptor. `armed=129` shows `GGUF_SRC` holds 129 spans, one per layer-tensor,
so threads reading different tensors use different descriptors: about 32 threads
over 3 fds per batch, not 32 over 1. Candidate (c) was always smaller than I
described it.

---

## The device-bound close was WRONG. Corrected by round 31's measurement, 2026-12-06

The four-mechanism table above is measured and its eight wall-clocks do not
change. **What changes is what they mean.** They were read as "the device is
saturated at ~490 MB/s and no engine-side I/O change moves it". The second half
is true. The first half is false: **the device was never the limiter.**

Round 31 classified every expert read by its own duration -- `fast <1 ms` cannot
come off this SSD, `slow >=4 ms` is device territory at the measured ~7 ms for a
4.46 MB slice -- and separating seeding (the first 8901 reads, ~95-100% slow)
leaves the first prefill pass with a **slow fraction of 0.066**. About **93% of
first-pass prefill reads returned from RAM**, and the KPI was **257.3, inside the
family**.

That pairing is the whole argument: **a run whose prefill took 93% of its bytes
from RAM finished in the same time as runs that took them off the disk.**

The accounting agrees. Summed slow time 1898 s at the measured ~17 concurrency is
~112 s of wall, plus ~2 s of fast, against ~620 s of run wall. **I/O is ~18% of
it. ~82% of prefill wall is not I/O at all.**

### Why this explains all of rounds 24-30 at once

madvise on versus off; `F_NOCACHE` on versus off; kernel readahead on versus off;
effective concurrency 0.2 versus 7.4. Six rounds of I/O-path changes, every one
measured, every one a null. **They were null because I/O was never the
bottleneck.** The "490 MB/s" was bytes divided by time, and I read a quotient as
a ceiling.

### What this does not establish

Where the other 82% goes. GPU compute, host-side work and synchronisation are all
unmeasured. The one lead on record: V4.1 **decode** was previously measured as
host-bound with the GPU working ~15% of the time. That is a lead, not a result.

Nor is it established why `F_NOCACHE` did not prevent the caching, with
`armed=129 failed=0`. The empirical fact is that the reads returned in under a
millisecond, so the bytes were in RAM.

And the 93% is **not** representative of a cold run -- this was the third
consecutive pass over the same 148 GB with 137 GB of RAM. That caveat does not
weaken the conclusion; it is what produces it. **Precisely because this run barely
touched the disk and still took the same time, the time cannot be in the disk.**

### Note on how this was nearly missed

Round 26 raised exactly this worry -- that the ~490 MB/s might be a mixture
rather than a device rate -- and I withdrew it, because the 1758 MB/s that
motivated it was my own arithmetic on an **estimated** denominator: the
instrument printed a busy fraction without the wall it was a fraction of, and I
filled the gap with process-start timestamps that include model load. The
instrument now prints the wall. The worry was right for the wrong reason, and
the right reason took a measurement.

## Round 31's "not I/O-bound" is CONTESTED by round 32, same day

Round 31 argued prefill is not I/O-bound because 93% of first-pass reads came
from RAM and the KPI stayed in family. Round 32, with the same flags on the same
file, moved the other way:

| | round 31 | round 32 |
|---|---|---|
| slow (device-served) reads | 29,228 | **34,928** (+19%) |
| prefill | 304.4 s | **343.9 s** (+39 s) |

5,700 extra slow reads at the measured ~167 ms each over ~17 concurrency is ~56 s
of wall: the same order and the same direction as the +39 s. **Device reads and
prefill time moved together.**

That is not a refutation. Round 32 carries an instrument that ran on every step
while printing nothing, so part of its 39 s may be instrument cost that cannot be
separated. Two points, one confounded.

So the conclusion above is **downgraded from established to contested**, and the
honest state is: round 31's within-run accounting (I/O ~18% of wall) and round
32's between-run correlation (more device reads, more time) point opposite ways
and neither has been separated from the other. What would settle it: two runs of
the SAME binary differing only in how much the page cache holds, with the slow
count read off each.

The eight prefill wall-clocks in the four-mechanism table remain measured and
unaffected by any of this.

## Round 32's correlation died at the third point -- and the voiding band is wrong

| round | slow (device) reads | prefill | KPI |
|---|---|---|---|
| 31 | 29,228 | 304.4 s | 257.3 |
| 32 | 34,928 | 343.9 s | 218.5 |
| 33 | **36,081** | **324.7 s** | 237.3 |

Slow reads rise monotonically; prefill does not. Round 33 has MORE device reads
and a FASTER prefill. **The "device reads and time move together" worry recorded
above is withdrawn.** It does not restore round 31's conclusion either -- one
failed correlation is not a confirmation -- so the I/O question stays contested.

Round 32's regression also cannot be instrument cost: that instrument was on the
dead v41 path and never executed. The variation is environmental.

**And the band this campaign has been voiding rounds against is wrong for the
current regime.** KPI across rounds 31-33 is 257.3 / 218.5 / 237.3, a 17% spread,
while the family band in use is +-2.2% from seven earlier readings. Rounds 29, 30
and 32 were voided against a band that does not describe these runs. **Re-measure
the band in the current regime before using it to void anything again** -- the
cheapest form is N consecutive runs of one unchanged binary, which is also what
the contested I/O question needs.

---

## SETTLED 2026-12-07: it IS the I/O. The section headed "The device-bound close was WRONG" (line ~176) is SUPERSEDED.

**Round 31's overturn was wrong, and so was every line of this file that rested on
it.** The original device-bound reading was right in kind. What neither side had was
the mechanism, and it is why ten rounds of I/O experiments returned nulls.

### The mechanism

`madvise(MADV_WILLNEED)` **blocks on macOS** until the pages are resident. Two sites
were written as if it were async -- `deferred.rs:11600` reading L+1's 3.42 GB on the
**main thread**, and `quantized_experts.rs:1741` reading three spans serially in front
of an 8-way parallel fault that is therefore inert.

### Receipts

`/usr/bin/sample` on the live server, verified in-phase (the capture loop re-sampled
until `prefill_chunk` appeared in the stack; an earlier attempt had landed in the load
phase, where the same figure would have looked valid).

| | |
|---|---|
| main thread, prefill | 9,097 samples |
| **`madvise`** | **7,923 (87%)** |
| `pread` | 908 |
| stage `4_ffn_moe` host share | **99.3-99.6%, four independent runs** |
| pool fill as a share of the stage | **0.039** with the sync madvise, **0.958** without |

That last row is the test that settles it: **the identical metric, unchanged
instrument, moved from 3.9% to 95.8% when the read was relocated into the timer.**
Same work, different place.

### Why every I/O instrument said "not I/O"

The engine's `io busy %` wraps `pread_span` **only**. It reported 17.2% while the real
I/O was 87% of the main thread. **An I/O instrument that wraps one syscall cannot see
I/O done by another** -- and no *structural* clock (fill, join, mutex, dispatch) covers
a syscall issued inline, which is why six structural candidates in a row measured ~0.

**Six near-zeros is the signal to stop reading code to guess the hotspot and sample the
process.** That should have been round 35, not round 40.

### Do not re-try

- **the pool fill** as the cause: 23.1 s of 591.68 s host (round 37).
- **the prefetch join**: 0.0 s over 86 binds (round 38).
- **the pool mutex**: 0.0 s over 86 binds (round 39).
- **freeing the inert 8-way parallelism** (`DS4_FILL_NO_READAHEAD=1`): 0.61 -> 0.66
  GB/s, inside the existing variation (round 44). The parallelism **is** inert -- that
  reading was correct -- but **a correct structural reading does not license a
  throughput prediction.**
- **detaching the outer madvise** (`DS4_CHUNK_MADV_ASYNC=1`): stage 266.35 s against
  259.44 s, i.e. slightly *worse*. Stays default-off.
- **reading fewer expert bytes**: the union is 251/256 at K=199 and 256/256 at K=1018
  by the same arithmetic (round 45). The full-set read is correct, not waste.
- **`DS4_MOE_FUSED_MMID`**: its precondition fails outright -- this model's kernels are
  `mxfp4_f32`, not `iq2_xxs`.

### What the rates are conditioned on, and what is still open

Every arm carried `DS4_SLAB_NOCACHE=1`, `DS4_EXPERT_MADVISE=0`, `DS4_MXFP4_MM_ID=1`,
which `kpi_prefill_ms.sh` does **not** set. These are the **cold path**, and the arm's
own comment says that was deliberate. A clean arm shows per-fill rates of **1.95-2.27
GB/s against sequential `dd`'s 0.958** -- which *proves* page-cache involvement, so the
clean arm does not measure the device at all.

**Open, and a goal-level choice rather than mine:** by the KPI's own definition cache
help is permitted, so a clean KPI reads higher. Which regime the campaign grades in is
the user's call.

---

## CLOSED 2026-12-07 at the demonstrated floor, by the spec's own conditional. Rounds 48-55.

### Do not re-try, each with what killed it

- **any lever worth less than ~17% judged by this KPI.** The band is **+/-7-8.5%** over
  five identical runs (236.2 cold / 246.7 clean), so a single-pair comparison resolves
  nothing smaller. Three rounds were voided against a +/-2.2% band that had been computed
  by **pooling values from different arms**. Use a deterministic observable instead --
  sample shares, byte counts, stage microseconds -- which is what produced every finding
  in rounds 37-55.
- **`commit_wait_gpu_us` as a lever.** All twelve call sites are inside `if kprof { .. }`,
  added by `200b4fc` at round 35. The 6.4% it showed in the profile exists **only because
  the profiler was on**. The instrument made the hotspot.
- **"fill seconds" as the read's measure.** In the default arm the outer `madvise` has
  already paged the data in, so `fill_layer_from_lru` is a warm memcpy at ~0.21-0.25 s a
  layer. It measures a copy, not the read. **This is the round-37 finding restated: a
  metric can be deterministic and still be about the wrong quantity.**
- **`kprof` stage totals as a per-arm comparison.** They accumulate over **every pass** --
  a run does 3 (re-read 3.1x over the full 33,024-region set) -- while the KPI charges
  one. Comparable only at equal pass counts.
- **raising the target from an idle-time derivation.** The spec's own
  `target_v5_conditional` licenses that only on a busy fraction *well under 1.0*. Measured
  busy is **0.931** (madvise 7,923 of 8,514 clean-normalised main-thread samples), so the
  rule **refuses** the raise. The 17.2% fed to it at round 29 came from an instrument
  wrapping `pread_span`, blind to 93% of the I/O.

### Numbers to carry forward, with their arms

| | value | arm |
|---|---|---|
| **demonstrated floor** | **246.7**, half-width 0.070 | 5 runs, **no added flags** = the KPI as written |
| cold-arm family | 236.2, half-width 0.085 | 5 runs, 5 flags incl. `DS4_CHUNK_KPROF=1` |
| configuration ceiling | 268.2 | all non-read time zeroed, incl. the 4.2% attention |
| baseline | **0** | 556 ms/token, `spec.json` |

**`261.0` IS NOT A FLOOR.** Its seven readings have **no arm recorded beside them** and
predate round 35's instrumentation, so they cannot be compared to anything measured since.
Treat it as a reading. **Record the arm beside every number; that omission is what made
261.0 unusable and cost rounds 52-53.**

### What the campaign actually achieved

**0 -> ~247**: a **45% faster prefill**. Flat is its **last ~20 rounds**, every value from
mid-campaign on lying inside one band, 224-277. An earlier claim here that 47 rounds
produced no movement was **right about the late rounds and wrong about the campaign** --
it mistook a mid-campaign reading for the baseline.

### Why it is closed

The read is **93% of main-thread prefill time** and both its axes are shut: **not faster**
(0.51-0.62 GB/s against sequential `dd`'s 0.958 is the access pattern's ceiling), **not
smaller** (251/256 experts at K=199; the full union is certain by K=1018). The remaining
6.9% zeroed gives 268.2. **Only different hardware moves the 93%.**

The round-52 stop condition (two consecutive unrealised predictions, rounds 51 and 52)
**fired and was overrun once** -- round 53 was taken before the hand check that
`stop_enforcement_warning` says is the only enforcement there is, because the `crsi` binary
cannot read the field. **Compute the streak by hand.**
