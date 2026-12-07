# v41-prefill round 63 -- prediction (written before measuring)

**Replicate pair 1, or kill it.** Pair 1 gave a ratio of **0.829** -- engine read rate
496 MB/s against a same-window device capability of 598.6 -- which fired the
engine-lever falsifier and reopened the read-rate axis that rounds 43-45 closed and
round 60 re-certified. **That is n=1 on the largest lever this campaign has ever
implied, so replication comes before anything built on it.**

Two design fixes carried from pair 1:

- **the cache threshold is now 834 MB/s, not 1500.** Pair 1's `probe_after` read
  1012.4, physically impossible for a strided read on a device whose bulk sequential
  rate is 834 today, yet it passed round 59's 1.5 GB/s rule. A strided read cannot beat
  bulk sequential; that is the bound.
- **`probe_after` is invalid by construction** and is recorded only as a cache witness.
  The run leaves the file hot, so the after-probe measures page cache, not the device.
  Only `probe_before` can serve as the device reference.

## Prediction

- metric: `engine read rate / probe-before rate` for pair 2. magnitude **+0.83**, band
  0.75-0.91.
- reasoning: I am predicting **replication of pair 1**, not a return to 0.96. Pair 1 is
  the only measurement taken with a same-window reference, and the two ratios near 1
  that contradicted it were cross-window and have been withdrawn. **If 0.829 was a
  fluke this prediction is wrong, which is the point of making it.**
- falsifiers, meanings fixed now:
  - **ratio in 0.92-1.04**: pair 1 was a fluke, the engine does track the device, the
    read-rate axis closes again, and **I will have reopened it on one bad point** --
    the cost of which is the four rounds now resting on it.
  - **ratio below 0.75**: the shortfall is larger than pair 1 showed and varies, so it
    is not a fixed engine inefficiency but something intermittent -- a different and
    harder problem than a constant 17%.
  - **`probe_before` above 834**: the before-probe is itself cache-contaminated, which
    can happen because the previous run also left the file hot; then the pair has no
    valid device reference and the design needs a cooling interval, not just ordering.
- not claimed: that a replicated 0.829 locates the shortfall. It would establish that
  ~17% of the device's concurrent capability is unused; **where it goes is a separate
  measurement**, and round 60 showed the strided shape itself does not account for it.
