# v41-prefill round 66 -- prediction (written before measuring)

**Build the lease guard, after two instrument errors in two turns about the same
thing.** Round 65 ran a device measurement with the lease REFUSED, and I attributed it
to a missing `&&`. Then I "found" that `crsi device acquire` exits 0 on refusal --
measured as `$?` after a pipe through `head`, which reports *head's* status. Measured
properly it exits **1**. So the tool is correct and nothing in it needs fixing; **the
failure was that I wrote no guard at all**, and the near-miss was recording a harness
defect that does not exist.

The deliverable is a wrapper that makes an unleased device measurement unlaunchable,
rather than a resolution to be careful.

## Prediction

- metric: fraction of this session's device-touching scratchpad scripts that contain no
  lease check. magnitude **+1.00**, band 0.80-1.00.
- reasoning: none of them was written with a guard -- `band.sh`, `clean.sh`,
  `leased.sh`, `modes.py`, `paired.sh` and the `rec*.sh` recorders all either read the
  device or launch something that does. `leased.sh` is named for the lease but I do not
  remember putting a check *in* it, which is exactly the kind of thing I should check
  rather than recall.
- falsifiers, meanings fixed now:
  - **fraction below 0.8**: some scripts DO guard, so the discipline was partly in
    place and round 65's failure was a regression from my own practice rather than its
    absence -- a worse finding, not a better one.
  - **`leased.sh` contains a real check**: then the guard already exists and the fix is
    to route everything through it, not to write a new one.
- not claimed: that a guard would have changed any measured number. Rounds 48 and 50's
  ten unleased measurements and round 65's one all produced readings that the leased
  rounds broadly confirm. **The guard protects the other workload on the box, not my
  data** -- and the box is at 43-51 GB and rising right now, which is why there is no
  device round this turn at all.
