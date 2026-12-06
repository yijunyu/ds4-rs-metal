# v41-prefill round 25 -- prediction (written before measuring, 2026-12-06)

## What round 24's gate established, and what it did NOT

    ds4_metal: expert-read path after seeding: pread taken=8901 declined=0

Taken fraction 1.000 against a predicted 0.9. And 8901 is not approximately
right, it is exactly right: 69 experts x 43 layers x 3 tensors = 8901, so the
instrument is sound. The positional read serves every expert copy and the
`madvise(MADV_WILLNEED)` issued just before it exists only for a
`copy_nonoverlapping` fallback that never runs.

**Round 23's framing of this was wrong and I am correcting it before measuring
anything.** It said the engine "pays for every expert byte twice". Thinking the
kernel semantics through: `MADV_WILLNEED` pulls those mmap pages into the PAGE
CACHE, and the `pread` that follows reads the same inode through that same page
cache, so it very likely HITS the pages the madvise just populated. That is one
device read, not two. What it does mean is that every expert byte transits the
page cache -- device, then page cache, then the `MTLBuffer` -- instead of going
to the destination directly: an extra copy and, more interestingly, RAM pressure
on a cache every byte must pass through.

That last point is the mechanism the round-20 regression was missing: 89.7 GB of
expert cache crowds out the page cache that every expert byte has to transit.
Still a hypothesis, but no longer a bare correlation.

So the 480 MB/s has four live candidates, and the gate eliminated only a fifth
(the fallback path):

    (a) the serial madvise loop blocks            <- this round, because cheapest
    (b) device -> page cache -> MTLBuffer transit <- strongest, next
    (c) all 32 threads pread on one shared fd
    (d) the destination is an MTLBuffer, not heap

## Design

Add `DS4_EXPERT_MADVISE` (default `1`, i.e. today's behaviour unchanged) and skip
the pre-copy madvise when it is `0`. One build, flag flipped between arms, so no
rebuild sits between the readings.

Primary metric is SEEDING TIME, not the KPI: it is pure I/O through the exact
function under test, 40 GB of it, with a known family of 74.9 / 76.5 / 84.8 s.
Arms A(on) / B(off) / A(on), each taken by starting the server, reading the
seeding line, waiting for the bind line and then stopping it -- the server is
idle at that point, seeding is finished and no command buffers are in flight, so
terminating there respects the drain rule. ~6 min an arm instead of ~22.

## Prediction

- magnitude **+0** on seeding time: no change beyond the family's own +-6%.
  `MADV_WILLNEED` is documented advisory and non-blocking, so I expect removing
  it to do nothing. I am running it anyway because it is the cheapest way to
  ELIMINATE candidate (a), and an elimination is worth a round when the next
  candidate costs an engine rewrite.
- this is a prediction of NO EFFECT, so it cannot be scored as a win. If seeding
  is unchanged, the round is realised and (a) is dead.
- falsifiers, in order of what each would mean:
  - seeding improves by more than 6%: the serial madvise loop WAS blocking,
    against the documented behaviour. Do not bank it before checking whether
    this kernel's WILLNEED on a file-backed range actually waits -- a win here
    means the manual page and this platform disagree, which is a finding in its
    own right.
  - seeding REGRESSES by more than 6%: the madvise was doing useful readahead
    that the pread then benefited from, so the page-cache transit is load-bearing
    in the opposite direction and candidate (b) gets stronger, not weaker.
  - the arms straddle the 74.9-84.8 family without a consistent sign, or
    |A1-A2| exceeds |A_mean-B|: inconclusive, and note that round 21 already
    showed a COLD FIRST ARM can manufacture exactly that pattern -- so A1 is
    discarded as warm-up if and only if A2 and B agree, and that rule is
    written down now rather than chosen after seeing the numbers.
- the KPI is not the primary metric here. If it is read it serves as a drift
  point only, and it must not be recorded as this prediction's delta.
