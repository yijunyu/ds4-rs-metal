# v41-prefill round 46 -- prediction (written before measuring)

**What does the harness measure when I stop adding flags to it?**

## The finding this round exists to repair, and it is mine

`kpi_prefill_ms.sh` sets its own environment: `DS4_SSD_STREAM=1`,
`DS4_V41_EXPERT_CACHE=96`, `DS4_SSD_CACHE_GB=40`. **Everything else came from my arm
script**, carried forward unexamined from round to round:

| flag | what it is |
|---|---|
| `DS4_CHUNK_KPROF=1` | instrument |
| `DS4_POOL_TIMING=1` | instrument |
| `DS4_MXFP4_MM_ID=1` | **changes the engine path** |
| `DS4_EXPERT_MADVISE=0` | **disables an expert madvise path** |
| `DS4_SLAB_NOCACHE=1` | **stops the page cache helping** |

**Three of the five are not instruments.** The arm's own comment names their origin --
*"Device-like (~550) vs cache-like (>5000) decides whether F_NOCACHE can help at
all"* -- so they were set for one early round's experiment and then copied into every
arm since.

The sharpest part: **rounds 40-44 were entirely about `madvise`, and the arm had an
expert madvise path switched off the whole time.** The 576-630 MB/s "device rate", the
147 GB read and the "0.62 GB/s is this pattern's ceiling" conclusion were all measured
with `NOCACHE` armed, whose purpose is to prevent caching from helping.

## What this does and does not invalidate

It does **not** invalidate the campaign's internal comparisons: if KPI 268.3 was
measured under the same arm, round-to-round deltas are still like-for-like. What it
puts in doubt is every **absolute** statement about the device and the engine -- and
those are exactly the statements rounds 42-45 used to argue the target is out of
reach.

Also: `--dry-run` means *one warm-up prefill only* (the script's own help), so the KPI
charges for a **cold** prefill. That is a defensible choice for a streaming engine, and
it is the KPI's, not mine.

## Prediction

- metric: KPI with the three behaviour flags dropped, instruments kept.
  magnitude **290**, band 270-330, against the recorded **268.3**.
- reasoning, so a miss is informative: `NOCACHE` actively discards pages, and the
  expert-read line reports `re-read 1.00x`, meaning nothing is read twice *within* a
  pass -- so on a cold single pass dropping it should help little. The expected
  movement comes from `DS4_EXPERT_MADVISE` returning to its default, which is the very
  mechanism five rounds just studied.
- falsifiers, meanings fixed now:
  - **KPI materially above 330**: the campaign's device-bound conclusion was an
    artefact of my own arm, rounds 42-45 need their absolutes re-measured, and the
    target may never have been out of reach. **I would rather find this than not.**
  - **KPI within ~5 of 268.3**: the three flags were inert for this path, the
    device-bound conclusion survives, and the only cost of the error was the doubt.
  - **KPI materially below 268.3**: the flags were *helping*, which would mean the
    campaign's baseline is better than the harness's own default and the arm has been
    flattering itself. That also needs saying out loud.
- not claimed: that the KPI definition should change. `--dry-run`'s cold prefill is
  the harness's choice and the protocol forbids me editing the measurement to move a
  number. **I am removing my own additions, not the harness's.**
