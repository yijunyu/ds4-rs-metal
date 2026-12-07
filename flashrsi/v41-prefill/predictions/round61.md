# v41-prefill round 61 -- prediction (written before measuring)

**Does the DEVICE's strided rate have two modes over time, or is the engine's low mode
the engine's own?**

Round 60 measured the bare strided pattern at a steady **~600 MB/s** while the engine's
two modes are **578** (3.6% below) and **511** (15% below). If the mode were a device
state, both should sit the same distance from what the device does with this shape.

Round 59's prescribed next step was a paired probe-run-probe design. **I am running a
cheaper and sharper one instead, and saying so**: four paired runs cost ~4 hours and
give four data points; **20 probes two minutes apart cost ~40 minutes and test the
device-mode hypothesis directly**, because a thermal, SLC or link-state mode acts over
minutes and would show up as the probe series visiting two levels.

## Prediction

- metric: relative spread of 20 strided probes taken 2 minutes apart over ~40 minutes.
  magnitude **+0.08**, band 0.02-0.20.
- secondary, the one that decides the question: **does any probe land within 3% of 511
  MB/s** (i.e. 496-526)? Predicted **no**.
- reasoning: round 60's five probes over ten seconds held 581-610 after the warm-up
  probe. Device thermal and SLC effects act over minutes, not seconds, so a 40-minute
  series is the right window -- but the engine's 511 is 15% below what the bare pattern
  sustains, and nothing in round 60 came close to it.
- falsifiers, meanings fixed now:
  - **probes visit 496-526**: the device genuinely has a slow mode, the engine's low
    mode is that mode, the canary works, and round 58's bimodality is environmental as
    I first read it.
  - **probes stay inside 0.06 and never approach 511**: the engine's low mode is **NOT
    a device state.** Then a ~15% engine-side cost appears on some runs and
    disappears on others, **which reopens the read-rate axis that rounds 43-45 closed
    and round 60 just re-certified** -- and the lever is worth ~15%, above the 14%
    mode split and therefore gradable.
  - **spread above 0.20**: the device is unstable on a timescale that makes any KPI
    reading uninterpretable, and the campaign needs a device-quiescence gate before
    every round, not a canary.
- not claimed: that an engine-side low mode, if that is what this shows, is findable.
  **It would be a 15% cost that appears on some runs of an unchanged binary** -- the
  hardest kind of defect to localise, and the honest next step would be per-run
  instrumentation, not a hypothesis.
