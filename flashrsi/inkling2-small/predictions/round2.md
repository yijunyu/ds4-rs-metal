# inkling2-small round 2 -- prediction (written before measuring)

Written while round 1's own run still holds the bus, so no round-2 data exists.

## The question

Round 1 measured the mechanism but produced no tok/s, because the configured 384 tokens
need about ten hours at the measured 40 MB/s. A short run would fit, but a short run is
only admissible if **the decode rate is flat in the number of tokens generated**.

The argument that it should be: nothing is ever resident. llama-bench held 0.0 GB after
45 minutes, and the retired campaign measured that a streaming run leaves nothing resident
and that residency decays in 10-12 minutes. If no token benefits from a previous token's
reads, every token costs the same and the rate does not depend on n.

The argument that it might not be: the first tokens also pay the model-load traversal, and
a 16 KB fault pattern may get some readahead benefit within a layer that a longer run
amortises differently. Neither is measured.

## Prediction

- metric: **ratio of the n=16 rate to the n=8 rate**. magnitude **+1.00**, band
  **0.85-1.15**.
- deciding secondary: the n=8 rate itself, predicted **+0.013 tok/s**, band 0.004-0.05.
  Derivation: 3.15 GB per token at the measured 40 MB/s is about 79 s per token, i.e.
  0.0127 tok/s. This is a prediction about the DEVICE path, and if the engine does better
  than it, some of the 3.15 GB is not being read per token -- which would itself be the
  finding.
- falsifiers, meanings fixed now:
  - **ratio outside 0.85-1.15**: the rate is NOT flat in n, so short runs are inadmissible
    and the band cannot be measured cheaply. The campaign would then need either a longer
    lease or a different KPI, and must say so rather than quote a short-run number.
  - **n=8 rate above 0.05**: more than 60 GB/s-equivalent of effective delivery, which the
    bus cannot do, so either the active-bytes figure is wrong or something is resident
    after all. Both are checkable and the round must name which.
  - **n=8 rate below 0.004**: worse than the device path alone explains, so the engine adds
    a cost beyond the reads -- and round 1's 1.7% CPU says that cost is not compute.
- not claimed: that 0.013 tok/s is Inkling-2-Small's decode rate. It is this engine's rate
  on this host, where the model cannot be resident and cannot be on fast storage. A number
  from this reader is a short-run rate and is labelled one.

## What was changed before measuring

- the reader's token count is now derived from the measured 40 MB/s rather than chosen, and
  is a parameter (INK_NTOK, INK_REPS) so round 2 can vary exactly that one thing;
- llama-bench's stderr is kept. It was going to /dev/null, so when round 1's run reached 55
  minutes there was no way to tell whether it was loading or generating -- which is
  precisely what decided whether it could be stopped. That question could not be answered,
  and the run was left alone for that reason.
