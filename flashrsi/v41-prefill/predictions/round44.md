# v41-prefill round 44 -- prediction (written before measuring)

Does the serial `MADV_WILLNEED` inside `fill_layer` defeat its own 8-way parallel
faulting?

## The twin of round 40's bug, inside the function round 40's bug was feeding

`quantized_experts.rs:1734-1747`:

```rust
// Kick ASYNC readahead for each whole tensor span, then fault in parallel
// stripes so the SSD queue stays deep. ~83% of chunk prefill wall
// was this loop single-threaded.
for t in [&qew.gate, &qew.up, &qew.down] {
    libc::madvise(t.mmap_ptr, t.mmap_len, libc::MADV_WILLNEED);
}
let threads = ...min(8);
for (t, buf) in [...] { std::thread::scope(|s| { for tid in 0..threads { s.spawn(...) }}) }
```

`MADV_WILLNEED` blocks on macOS, so these three calls read the whole 3.42 GB here,
serially, on one thread. **The eight stripe threads then fault pages that are already
resident**, so the SSD queue the comment wants deep is never deep.

The comment records why the parallelism was added -- *"~83% of chunk prefill wall was
this loop single-threaded"* -- and the readahead in front of it silently re-serialized
exactly what it was meant to parallelize. **Live code, eight threads, doing nothing**,
because the work finished one line above. An inert fix whose test passes.

This also explains **576 MB/s measured against 958 MB/s for sequential `dd bs=16m`**
on the same device: one stream gets 576, and the deep queue never ran.

## A single-variable A/B against an arm already measured

`DS4_FILL_NO_READAHEAD=1` skips the inner readahead. Run it **with
`DS4_CHUNK_MADV_ASYNC=1`**, because the fill is only the reader in that
configuration -- and rounds 41/42 already measured that arm at **0.59-0.63 GB/s**,
43 fills, 255.2 s. So the comparison is one flag against a measured baseline, not a
new pair.

## Prediction

- metric: per-layer fill throughput, GB/s. magnitude **0.90**, band 0.70-1.05,
  against the measured **0.61**.
- the ceiling that bounds it: the T7 is on USB 3.2 Gen 2, ~10 Gbit/s, and sequential
  `dd` on this device measured 0.958 GB/s. **I am not predicting past the link.**
- consequence if it lands, stated now so it cannot be fitted later: 147.06 GB at
  0.90 GB/s is 163 s, plus the ~38 s of engine time above the read, giving 201 s =
  197 ms/token = **KPI ~359**, which would pass the 324 target. **That is an
  arithmetic consequence, not a second prediction**, and it dies with the first
  number if the first number misses.
- falsifiers, meanings fixed now:
  - **throughput unchanged near 0.61**: the stripe threads are not the limit --
    either they were already doing the reading and the madvise was free, or the
    device gives 0.6 GB/s for this pattern regardless of queue depth. Then 576 MB/s
    IS this pattern's ceiling, the round 43 question is answered against us, and the
    target needs its justification re-derived from that.
  - **throughput rises but stays below 0.70**: the mechanism is real and partial,
    and the next question is stripe count (currently capped at `.min(8)`).
  - **throughput above 1.05**: suspect the measurement, not the device. That would
    exceed sequential `dd` on the same hardware, which means pages were already warm
    -- check the re-read multiplier in the expert-read line before believing it.
- not claimed: a KPI win. The KPI is measured by the harness, the spread is 54%, and
  this round's observable is the fill rate, which is deterministic enough to read
  from one arm. **The KPI claim, if any, needs its own round.**
