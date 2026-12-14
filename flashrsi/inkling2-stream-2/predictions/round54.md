# Round 54 - what does this host's internal volume read at, and is 5 GB/s a swap rate?

Written 2026-12-14, before the measurement.

Numbered 54. Round 49 is written and unmeasured and is BLOCKED: its instrument
has to go into `inkling2_session.rs`, and the parallel session is holding that
file with uncommitted round-51 work. This round supplies the one quantity round
49's P2 names and leaves open - `r`, "the measured internal read rate" - so that
round 49 can be scored the moment it runs. It touches no source file at all.

## Why it matters

The operator's reading of the campaign is that the warm decode's 4.97-5.78 GB/s
"is between SSD and memory, not memory". Four mechanisms are now closed by
measurement (address space and page alignment, cache capacity, virgin
destination pages, per-command-buffer queue latency at 0.1881 ms), so that
reading is the only candidate left for the engine's 5.8-8.0x. Its mechanism is
swap: `swap_used` is 24.9 of 26.6 GB, the pin tier is deliberately anonymous
(the round-36 comment says "owned bytes cannot be evicted by the file cache"),
anonymous pages go to swap rather than being dropped, and the tier's `hits`
counter reports a hash-map lookup, not a resident page.

Swap on this host lives on the internal volume. If that volume reads near
5 GB/s the coincidence with the engine's 4.97-5.78 is striking; if it reads at 2
or at 9 the coincidence weakens and the mechanism needs a different shape.

## The measurement

Sequential read of 2 GiB from a large file already on the internal volume, with
`F_NOCACHE` set on the descriptor so the bytes do not enter the page cache. The
file is `~/models/coder-store/Engram-IQ4_NL.gguf`, opened read-only and not
modified; it was byte-verified against an external duplicate earlier in this
session and is not in use by any process here.

**`F_NOCACHE` is the point, not a detail.** The host has 1.7 GB free with 24.9 GB
swapped, and the other session's throughput depends on hours of warm page cache
over the model on the USB volume - a memory note in this repository records that
round 24's result required exactly that. An ordinary 2 GiB read would evict part
of it. `F_NOCACHE` keeps this measurement off that cache entirely, and nothing
is purged.

Three passes at three different offsets, median reported, so a single
prefetch-friendly region cannot set the figure.

## Predictions

P1. The internal volume reads **4.0-7.0 GB/s** with `F_NOCACHE` - the range an
    Apple-silicon internal NVMe of this generation sustains. Witness: the
    printed GB/s.

P2. **The engine's rate is inside or just under that band.** The engine's
    measured 4.97-5.78 GB/s falls within P1's range, which makes "these bytes
    came off the internal volume" arithmetically consistent rather than merely
    analogous. Witness: the comparison printed beside the rate.

P3. The three passes agree within **15%**, so the figure is a volume rate and
    not one region's prefetch.

## Falsifiers

- **F1**: under 2.5 GB/s or over 9 GB/s. The engine's 4.97-5.78 is then NOT the
  internal volume's rate, and if the swap hypothesis survives round 49's
  residency figure it must do so with a different mechanism than a plain
  sequential read - compression bandwidth, for instance, which is CPU-bound and
  has no reason to match a disk.
- **F2**: the three passes disagree by more than 30%. The instrument measured
  regions, not the volume, and no figure is quoted.
- **F3**: `F_NOCACHE` cannot be set, or `vm.swapusage` or free memory moves by
  more than 1 GB across the measurement. The read is abandoned rather than
  completed, because its cost to the other session would exceed its value here.

## What is NOT claimed

This measures a disk, not the engine. A matching rate is consistency, not proof:
round 48 has already recorded that `mincore` residency disagreed with what the
engine pays three times, and this round cannot tell a swap read from any other
source of a 5 GB/s ceiling. It removes an unmeasured term from round 49's
arithmetic, and that is all. No KPI claim; the KPI carries at round 43's 0.491.
