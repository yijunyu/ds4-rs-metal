# v41-prefill round 47 -- prediction (written before measuring)

**Restore a comparable KPI, and measure the band that decides what this campaign
can detect at all.**

## Why this round is about the instrument, not the engine

Round 46 could not score its prediction: no `kpi.out`. r44 and r46 produced none
while r39, r41 and r45 did, and the two failing arms differ from the working ones
only by a directory name and a flag list -- both syntactically valid. `rc=done`
appears in **every** arm's log, including the working ones, so it was never the
breakage signal I first read it as.

I am not spending another round on that plumbing. The KPI reader is called
**directly**, with both streams captured here, which takes the arm out of the loop.

## The measurement problem this round must quantify

Recorded KPI values in this regime: **268.3** (the campaign's baseline) and **173.3**
(round 39). That is a spread of **54%** on an unchanged binary and an unchanged flag
set. Four rounds have been voided against a +/-2.2% band that was wrong for this
regime, and I have twice had to refuse a KPI comparison because of this spread.

**A campaign that cannot see an effect smaller than 54% cannot grade its own
levers.** That is more important than any single lever still outstanding.

## Prediction

- metric: KPI in the cold-path regime (`DS4_SLAB_NOCACHE=1`,
  `DS4_EXPERT_MADVISE=0`, `DS4_MXFP4_MM_ID=1`, instruments on).
  magnitude **220**, band **173-268** -- deliberately the full observed spread,
  because predicting a tighter band would be pretending to a precision the
  instrument has never shown.
- the real question, registered as the one that matters: **does the value land inside
  173-268 at all?** Inside means the spread is the regime's and the campaign must
  re-base its voiding band on N consecutive runs before grading anything again.
  Outside means something else changed today -- my madvise/readahead flags are
  default-off, but `DS4_FILL_NO_READAHEAD` and `DS4_CHUNK_MADV_ASYNC` are new code
  paths and a default-off flag can still shift a binary.
- falsifiers, meanings fixed now:
  - **outside 173-268**: a code change of mine has moved the baseline, and the first
    suspect is the two new flag sites, which must be verified inert when unset before
    any further round is graded.
  - **inside, near 268**: the baseline reproduces and the 173.3 was the outlier.
  - **inside, near 173**: the baseline itself is uncertain and 268.3 should not be
    quoted as "the KPI" without the band beside it. **I have been quoting it bare for
    many rounds.**
- not claimed: any improvement. **This round grades the instrument, not the engine.**
