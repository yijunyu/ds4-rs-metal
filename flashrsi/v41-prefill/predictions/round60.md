# v41-prefill round 60 -- prediction (written before measuring)

**A canary in the engine's own pattern, and a test the campaign never ran.**

Round 59 killed the `dd` burst as a canary: nine probes spread only 0.022, so the mode
does not live in bulk sequential throughput. Its pre-registered consequence was that
the mode belongs to the **strided** pattern -- 4 MiB regions scattered over 148 GB --
so the canary must replicate that.

Building it also tests something this campaign has asserted for ~20 rounds and never
measured: **that the engine's 0.51-0.58 GB/s is what the access pattern costs.** Every
"the read cannot go faster" claim rests on it, including rounds 43-45's closure of the
read-rate axis. A canary that reads the same *shape* with none of the engine in it
settles whether the pattern alone accounts for the rate.

## Design

256 pread calls of 4 MiB at offsets spread across the GGUF, `F_NOCACHE` set so the
device is measured rather than the page cache -- 1 GiB a probe, five probes, ~10 s
total against the KPI's ~1 hour.

## Prediction

- metric: mean MB/s of five 256-region strided probes. magnitude **+550 MB/s**, band
  450-650.
- reasoning: the engine's own two modes are 511 and 578 MB/s on this shape, and
  round 59 measured bulk sequential at 834 MB/s today. If the shape is the whole
  explanation, a bare strided probe should land in the engine's range and well below
  sequential.
- falsifiers, meanings fixed now:
  - **above 700 MB/s**: the pattern does **not** account for the engine's rate -- the
    gap between a bare strided read and the engine's 511-578 is then engine cost, and
    **the read-rate axis that rounds 43-45 declared exhausted is reopened.** This is
    the outcome that matters, because it would mean a lever exists where the campaign
    recorded none.
  - **below 450 MB/s**: the bare pattern is *slower* than the engine achieves, so the
    engine's readahead and threading are already buying something, and the pattern
    bound is tighter than the engine's measured rate -- the axis stays closed and
    `DS4_FILL_NO_READAHEAD`'s inertness (round 44) needs re-reading.
  - **spread above 0.14 across the five probes**: the canary itself carries the mode,
    and five probes 2 s apart can see it -- then the canary works and the mode is
    identifiable in ~10 s.
- not claimed: that this canary predicts a run's mode. That needs the paired
  probe-run-probe design round 59 specified, over several runs. **This round only
  establishes whether the instrument can see the quantity at all.**
