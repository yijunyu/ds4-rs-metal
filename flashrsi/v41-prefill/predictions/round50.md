# v41-prefill round 50 -- prediction (written before measuring)

**Grade the KPI in the regime the KPI script actually defines.**

Every arm from round 24 on carried `DS4_SLAB_NOCACHE=1`, `DS4_EXPERT_MADVISE=0`,
`DS4_MXFP4_MM_ID=1`. **`kpi_prefill_ms.sh` sets none of them.** So for 26 rounds the
campaign has graded in a regime its own KPI does not specify, and I have been calling
that a goal-level question for the user. It is not: removing flags the script never
asked for is not a goal change, it is reading the instrument as written.

Round 49 closed the cold path -- the read alone costs 258-294 s against a target budget
of 236.4 s, so the target is unreachable there whatever the overhead. **Whether it is
reachable at all now rests entirely on this regime, which has never been measured.**

## Design

Five consecutive runs of `kpi_prefill_ms.sh` with **no added flags at all**, same
binary, concurrent load recorded per row -- the round-48 protocol, one variable
changed.

## Prediction

- metric: mean KPI over 5 clean runs. magnitude **+290**, band 240-400.
- reasoning, stated so it can be wrong: a clean arm showed per-fill rates of
  **1.95-2.27 GB/s against sequential `dd`'s 0.958**, which proves page-cache
  involvement. But the model is 156 GB on a 137 GB machine, so the cache cannot hold
  the working set and the help must be partial. The recorded **baseline 261.0** was
  itself presumably taken clean, and it sits inside the cold-path band -- which is the
  reason I am not predicting a large jump despite those rates.
- falsifiers, meanings fixed now:
  - **clean mean within 8.5% of the cold mean 236.2** (i.e. 216-256): the NOCACHE
    distinction does not matter, and **every "regime" caveat I have attached to this
    campaign's numbers for the last dozen rounds was noise.** That would be a
    self-correction worth more than the measurement, and it would mean round 49's
    unreachability verdict applies to the KPI as written, closing the campaign.
  - **clean mean above 324**: the target is reachable in its own regime, the whole
    cold-path analysis was answering a question the KPI never asked, and the campaign
    reopens with the levers re-ranked in this regime.
  - **clean mean above 400**: the read is being served from cache to a degree that
    makes the KPI a cache-history metric rather than a prefill metric -- then the KPI
    itself is the thing to question, not the engine.
- not claimed: that a higher clean KPI means the engine got faster. **It would mean
  the measurement permits help the cold path refuses.** Which of the two a user cares
  about is the goal-level question -- and *that* one is still the user's, not mine.
