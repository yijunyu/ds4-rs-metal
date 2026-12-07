# v41-prefill round 65 -- prediction (written before measuring)

**Measure the residency instead of correcting for it with a guessed coefficient.**
Round 64 proved `F_NOCACHE` does not stop reads from resident pages, and estimated the
overstatement of `probe_before` at 7% from one hot-file comparison. **A coefficient
taken from one state is not a correction**; the residency can be measured directly.

Method: time **each** 4 MiB read individually. A cache hit returns in microseconds (the
14.5 GB/s pass proves it), a device read in milliseconds. The fraction below a
threshold IS the resident fraction, and **the rate computed from only the device reads
is the reference the paired design actually needs.**

## Prediction

- metric: resident fraction of 512 random 4 MiB regions. magnitude **+0.27**, band
  0.10-0.45.
- reasoning: the engine runs at `DS4_SSD_CACHE_GB=40` against a 145 GiB file, so about
  40/145 = 0.27 of it can be resident, and the probes land uniformly.
- **the consequence worth stating before measuring**, because it cuts against the axis
  I reopened: if 0.27 of reads are served at 14.5 GB/s and the aggregate is 598.6, then
  the device-only rate is **442 MB/s** -- and the engine's 496 MB/s *exceeds* it. That
  would put the ratio above 1, **close the read-rate axis again**, and mean the
  engine's access pattern beats my strided probe rather than falling short of it.
- falsifiers, meanings fixed now:
  - **resident fraction below 0.05**: the probes are essentially pure device reads, the
    7% correction was wrong, and the 0.829/0.906 ratios stand as measured -- the axis
    stays open at 9-17%.
  - **device-only rate above the engine's 496-550**: the engine is slower than a bare
    strided read even after the correction, and the shortfall is real but smaller.
  - **device-only rate below 496**: the engine is FASTER than the bare probe, the axis
    closes, and the two pairs' apparent shortfall was an artefact of a cache-inflated
    reference. **I would then have reopened the axis twice on a reference I had not
    validated** -- rounds 62 and 63 both rest on it.
  - **no clear bimodal split in the per-read times**: the threshold method does not
    work here and the residency has to be measured another way.
- not claimed: that this settles the shortfall. It settles the **reference**, which
  every ratio in rounds 62-64 divides by.
