# v41-prefill round 59 -- prediction (written before measuring)

**Find a device-side canary for the mode, cheap enough to run before every round.**

Round 58 measured two tight modes 13.9% apart -- 252.6 and 287.7 -- with **identical
request patterns** (106,496 reads over 33,024 regions, 69 slots/layer, byte for byte in
all five runs). So the variation is device-side. **Until the mode can be identified
before a run, no engine lever below 14% can be graded on this KPI, and the campaign's
last lever (6.9%) is below it.**

A canary has to be cheap. The KPI costs ~1 hour a reading; **10 x 1 GiB `dd` probes at
distinct offsets of the same GGUF cost ~20 s.** If the device's bulk rate is bimodal
too, that buys mode identification at 1/180th of the cost.

## Prediction

- metric: relative spread of 10 one-GiB `dd` probes, `(max-min)/(2*mean)`, at distinct
  offsets of `/Volumes/T7 Shield/LLMs/DeepSeek-V4-Flash-MXFP4.gguf`. magnitude
  **+0.14**, band 0.03-0.30.
- reasoning: the KPI's two modes are 0.511 and 0.578 GB/s on the engine's strided
  4 MiB pattern. If the cause is the device -- thermal, SLC, link state -- a bulk
  sequential read should see the same two levels. **The prediction is that the mode is
  a property of the device at a given moment, not of the access pattern.**
- falsifiers, meanings fixed now:
  - **spread below 0.03**: bulk sequential reads are stable, so the mode does **not**
    live in the device's bulk rate. It would then be a property of the *strided*
    pattern -- 4 MiB regions scattered over 148 GB -- and a canary has to replicate
    that pattern rather than `dd`. That is a more expensive canary and a more
    interesting finding.
  - **any probe above 1.5 GB/s**: that read came from page cache, not the device, and
    the probe is measuring the wrong thing -- those rows must be dropped and the probe
    redesigned with cache-defeating offsets before any conclusion.
  - **spread above 0.30**: wider than the KPI's own mode split, so the probe is picking
    up something the KPI does not see (file layout, fragmentation across offsets) and
    cannot serve as its canary.
- not claimed: that finding a canary rescues the 6.9% lever. A canary lets a round
  **report which mode it ran in**; grading a 6.9% change still needs either paired runs
  within one mode or a deterministic observable. **The canary buys honesty about the
  mode, not resolution.**
