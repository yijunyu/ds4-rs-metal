# v41-prefill round 31 -- prediction (written before measuring, 2026-12-06)

Before the duty cycle can mean anything: **where do the bytes come from?**

## Why this is the root question, not a refinement

Rounds 29 and 30 agree, across two instruments with different perturbation
profiles, that the busy fraction at the end of the first prefill pass is
**0.193**. That number is measured. What it cannot be is the duty cycle of
DEVICE reads, because of an arithmetic fact:

In the window from the end of seeding to `reads=16384`, the engine moved 33.4 GB
with 19 s of busy time. That is **1758 MB/s while reads were outstanding** --
above the **~1050 MB/s practical ceiling of USB 3.2 Gen 2**. Not above my
single-stream `dd` figure, above the LINK. No amount of parallelism reaches it.

So some reads are returning from RAM. And fast reads contribute many bytes while
contributing few busy nanos, which **deflates the busy fraction and inflates the
implied rate -- both in the direction that flatters the duty-cycle hypothesis**.
That is exactly why 0.193 is not being banked as "the device is idle 81% of the
time", which is what it would superficially say.

If a large share of reads are RAM-served, then the **~490 MB/s this campaign has
called the engine's device rate since round 21 is not a device rate at all** but
an average over two populations, and the baseline under twenty rounds of work --
including the four-mechanism floor in STOP.md -- is measuring something other
than what its name says. The eight prefill wall-clocks in that table are
measured and do not change; their INTERPRETATION would.

## Design

Classify every read by its own duration, which is already timed:

    fast  < 1 ms     a 4.46 MB slice cannot come off this SSD this fast -- RAM
    mid   1-4 ms     deliberately left as its own class, not forced to a side
    slow  >= 4 ms    device territory; ~7 ms is the measured time for this size

Counts plus summed nanos for fast and slow, on the periodic line that rounds
26-30 proved prints on the served path. Five relaxed atomics per read against a
read that takes milliseconds.

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: fraction of first-pass expert reads in the **slow** class, i.e.
  genuinely device-served. magnitude **0.85**, band 0.60-1.00.
- why 0.85 and not 1.0: the first pass has a re-read factor of 1.00, every read
  a first touch of its region, and `F_NOCACHE` is armed on all 129 descriptors.
  By every mechanism I can name, these reads MUST hit the device. I am predicting
  mostly-slow because that is what my model says, while recording that the model
  already failed once here -- the 1758 MB/s says it is wrong somewhere.
- falsifiers, with meanings fixed now:
  - **slow fraction below 0.6**: a large minority or more of first-touch reads
    return from RAM despite `F_NOCACHE`. Then the 490 MB/s baseline is a mixture,
    the duty-cycle hypothesis is unmeasurable until the populations are split,
    and `STOP.md`'s four-mechanism floor needs its interpretation rewritten
    (not its numbers). This is the outcome that costs the most to be true, so it
    gets the clearest trigger.
  - slow fraction at or above 0.6 AND the implied device rate still exceeding
    1050 MB/s: the contradiction survives the split, which would mean the timing
    itself is wrong -- most likely that `t0.elapsed()` is not measuring what I
    think, and the next step is a standalone read of the same file with the same
    call, timed outside the engine.
  - KPI outside the family's +-2.2% of 260.9 for a THIRD consecutive instrumented
    round: then the drop is not explained by any instrument and the harness is
    compromised. In that case stop adding instruments and settle the confound
    first -- Spotlight indexing is enabled on the measured volume and is the one
    named, unactioned suspect.
- not claimed: that fast reads imply a bug. A RAM-served read is a cheap read;
  the problem is only that calling their average a device rate has mis-set this
  campaign's entire frame of reference.
