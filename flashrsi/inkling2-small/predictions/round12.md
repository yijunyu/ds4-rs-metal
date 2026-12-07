# Round 12 -- prediction, written before the drive is touched

**Why this round exists.** Round 11 established that path (1) is not memory-blocked
(9.688 GB working set, 11.9x headroom) and then derived, under the named assumption of
uniform expert routing, that **~1.45 GB per token must come off the drive**, so sustaining
the registered KPI of 6.49 tok/s would demand **~9.4 GB/s** in 9.5-12.4 MB random reads.
That was arithmetic, not a measurement. If it holds, path (1) delivers a working engine
that still misses its target, and 5,000-6,000 lines is the wrong thing to spend next.

**The weights live on an external USB APFS volume** (`/dev/disk8s1`, Protocol USB, Device
Location External) -- confirmed before predicting, because the whole round turns on which
device it is.

## Metric

`drive_random_read_GB_s` -- sustained read bandwidth on `/Volumes/Data` at the slice size
the engine would actually use: 9.5-12.4 MB, random offsets inside the expert region.

**Predicted: 0.75 GB/s. Band [0.4, 1.2] GB/s.**

Basis: a USB-attached SSD on this class of machine is practically capped by the bus
(USB 3.2 Gen 2, 10 Gbit/s, ~1.1 GB/s of payload at best), and slices of ~10 MB are large
enough that seek overhead is a small fraction, so random should land near sequential.

## Derived predictions, stated now so they can be wrong

- `max_decode_tok_s_streaming` = measured bandwidth / 1.45 GB per token.
  **Predicted 0.52 tok/s, band [0.28, 0.83]** -- i.e. **8-23x short of 6.49**.
- `warm_fraction_needed_for_6.49`: to reach the target the drive may supply at most
  `B / 6.49` GB per token, so the share of each token's 3.849 GB that must already be
  resident is `1 - B/(6.49 x 3.849)`. **Predicted 97.0%, band [95.2%, 97.4%]**, against
  the **62%** that uniform routing over a 115 GB-of-184.73 GB cache would give.

If those hold, the honest conclusion is that **no streaming engine reaches 6.49 tok/s on
this host with this quantisation**, and the KPI stays unmeasurable for a second,
independent reason -- bandwidth rather than capacity.

## Falsifiers, registered before measuring

1. **The drive is fast.** >= 9.4 GB/s makes the bandwidth wall vanish and leaves path (1)
   unobstructed. (An external USB volume reaching that would itself be the finding.)
2. **The instrument does not work.** The round must prove `F_NOCACHE` actually bypasses the
   page cache: the *same* offsets are read twice, once with `F_NOCACHE` set and once
   without after a warming pass. If cold and warm are within 2x, the bypass is not
   happening, and the round is **VOID** -- not a negative result. This matters because the
   campaign's standing constraint forbids purging the page cache, so bypass is the only
   legal instrument.
3. **Slice size does not matter.** If 1 MB, 10 MB and 64 MB slices all read at the same
   rate, then the figure is a bus limit and the engine's access pattern is irrelevant to
   it; if small slices are much slower, the engine's slice geometry becomes a lever worth
   its own round.
4. **The warm path is not fast enough either.** If page-cache hits do not come back at
   many GB/s, then even a 100% warm token cannot hit 6.49 tok/s and the ceiling is lower
   still, for a third reason.

## What this round does NOT do

It does not measure expert routing. Routing decides where between the two extremes the
truth sits -- 0% warm gives the drive-bound rate, 100% warm gives a memory-bound ceiling of
3.849 GB per token against ~800 GB/s -- and routing cannot be measured for Small on this
host, because Small cannot be loaded here at all. Any routing figure taken from Mini would
be a different model's distribution. So this round measures the two endpoints and reports
the break-even warm fraction, which is the decision-relevant quantity that does not need
the model to run.

## Method

- Standing constraint respected: **the page cache is never purged.** Cold reads use
  `fcntl(fd, F_NOCACHE=48, 1)`, which bypasses the cache for one descriptor and leaves
  everyone else's cached pages intact. Memory tenants were checked first: a 29 GB
  `llama-server` belongs to another session and is left running.
- Offsets are drawn at random inside the expert tensor region of shards 2-5, aligned to
  the slice size, read with `pread`, and timed individually so the distribution -- not just
  the mean -- is reported. Bytes are counted from what `pread` returned.

---

# Outcome -- the first instrument failed its own self-check, and the drive is 42x short

## The instrument, first

**F2 fired.** `F_NOCACHE` did **not** bypass the page cache: the same offsets returned
**14.6 GB/s** with the flag set against **12.4 GB/s** warm -- faster, not slower. Resident
pages were served from memory regardless of the flag. By the rule registered above, that
instrument is **VOID**.

The round was not rescued by reinterpreting its output. A different instrument was built:
read every offset **twice** and classify a sample cold only when the first read takes more
than 10x the second. It proves itself on every sample -- the separation came out **44x to
234x**, and **79 of 80** samples classified cold. The page cache was never purged, which
the campaign's standing constraint forbids, and the 29 GB `llama-server` belonging to
another session was checked and left running.

## The numbers

| slice | cold median | warm second read | separation |
|---|---|---|---|
| 1 MB | **0.0918 GB/s** | 21.48 GB/s | 234x |
| **10 MB** (the engine's size) | **0.2182 GB/s** (0.2223 aggregate) | 13.22 GB/s | 61x |
| 64 MB | **0.2537 GB/s** | 11.30 GB/s | 45x |

**Predicted 0.75 GB/s, band [0.4, 1.2]. REFUTED -- 3.4x below the band floor.** The basis
was wrong in its premise: the USB bus is not the limit, the device is. `/dev/disk8s1` is a
25 TiB external APFS volume with 20 TiB free, which is an array, not the single SSD the
prediction imagined.

**F3 fired:** slice size matters, and the lever is bounded. 1 MB costs 2.38x; 64 MB buys
only 1.16x. No amount of read coalescing closes the gap below.

**F1 and F4 did not fire,** F1 decisively in the opposite direction.

## What it means for path (1)

| quantity | value |
|---|---|
| expert bytes per token | 3.849 GB |
| off-disk per token, uniform routing over a 115.4 GB cache in a 184.73 GB pool | **1.4436 GB** |
| **decode ceiling** = 0.2223 / 1.4436 | **0.154 tok/s** |
| shortfall against the registered 6.49 tok/s | **42x** |

The gap is not in the engine. A perfectly written streaming `inkling2` path would run at
about **0.15 tok/s** on these weights on this drive.

Restated as a property of routing rather than of code -- to reach a given rate, the share
of each token's expert bytes that must *already* be resident is:

| target | disk may supply | warm fraction needed |
|---|---|---|
| 6.49 tok/s | 0.0343 GB/token | **99.11%** |
| 1.00 tok/s | 0.2223 GB/token | 94.22% |
| 0.50 tok/s | 0.4446 GB/token | 88.45% |

**At most 62.5% of the expert pool can be resident at all.** So 6.49 tok/s requires routing
that concentrates 99% of its mass into 62% of the experts. That is a measurable claim about
the model -- and it cannot be measured here, because Small cannot be loaded on this host.

## And moving the weights does not obviously fix it

6.49 tok/s at uniform routing needs **9.37 GB/s**, which is at or above what an Apple
Fabric internal SSD delivers -- and the internal volume has **69 GiB available** against
190.6 GB of weights, so it would first need 820 GiB freed. The arithmetic is here so nobody
spends a day clearing disk on the assumption that it closes the gap.

## The method rule this round earned

An instrument must prove itself **on the same data it will be trusted on**. `F_NOCACHE` is
widely described as bypassing the cache; on this path it did not. Only the per-sample
double-read separation established that these were device reads at all.
