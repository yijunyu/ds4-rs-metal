# v41-prefill round 52 -- prediction (written before measuring)

**Where did +324 come from?** Rounds 49-51 showed the read alone costs more than the
target's entire budget, so the target rests on a premise. This round finds out which,
spending no run. It does **not** change the target: that is the user's call, and this
round exists to put a measured basis under it.

Known inconsistency, noted rounds ago and never chased: `kpi_prefill_ms.sh:14` defines
the target as `556 - 150000/1019` = **408.8**, while `spec.json` says **324**. Two
numbers, one campaign.

## Prediction

- metric: whether +324's recorded derivation assumes a read rate at or above the
  **0.958 GB/s** of sequential `dd`. magnitude **+1** (it does).
- reasoning: 324 means 232.6 ms/token, or 236.4 s. The expert set is 147.06 GB, so a
  236.4 s budget implies **0.62 GB/s** *if the read were the only cost* -- which is
  almost exactly the rate actually measured. That near-coincidence is what made me
  call the target "the device floor" in round 49, and it is suspicious: a target set
  from a *sequential* rate (0.958 GB/s -> 153 s, leaving 83 s for everything else)
  would land near here too. **Those two derivations are a factor of 1.5 apart in the
  read and land within a few percent in the total, so the total alone cannot tell them
  apart.** The record has to say which.
- falsifiers, meanings fixed now:
  - **no derivation is recorded at all**: then +324 is a number without a basis, the
    campaign has been graded against an unjustified target for 52 rounds, and *that*
    is the finding -- more useful than any lever.
  - **the derivation assumes 0.51-0.62 GB/s**, the measured rate: the target was set
    knowing the read's true cost, it was always arithmetically impossible, and the
    error is in the target's author, not in the engine.
  - **the derivation is the 150000 ms of `kpi_prefill_ms.sh:14`** (408.8): then the
    script and the spec encode different goals, and which one the campaign has been
    chasing depends on which file a given round read.
- not claimed: that an unjustified target should be lowered. **A target that the
  hardware cannot meet is still the right target if the hardware is meant to change** --
  a faster SSD moves the 87% directly. Whether that is on the table is not something
  the record can tell me.
