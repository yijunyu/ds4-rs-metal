# v41-prefill round 26 (rewritten) -- prediction, written before measuring 2026-12-06

The first round 26 is retracted in `round26.md`. This replaces it, and it is a
different question: an INSTRUMENT round that gates candidate (b) the way round 24
gated (a), instead of making an edit on an unverified mechanism.

## Why not finish candidate (a) first

Cheapest-first was the right order while (a) cost 6 minutes an arm. Round 25
established that seeding time is unusable as an A/B metric here -- it reads
39.7 GB, which FITS in 137 GB of RAM, so it measures cache history (58% spread)
rather than code -- so (a) now costs the same ~22 minutes an arm as everything
else. At equal cost the rule changes: spend the arm on the candidate whose
outcome changes the next move either way. (a)'s predicted outcome is "nothing",
which eliminates a candidate without moving the KPI. So (a) is deferred, not
abandoned, and `DS4_EXPERT_MADVISE` stays in the tree for it.

## The question (b) actually turns on

Candidate (b) says every expert byte transits the page cache -- device, page
cache, `MTLBuffer` -- so ~40 GB of expert bytes are cached TWICE: once by the
kernel and once in the engine's own slot cache. `F_NOCACHE` on the expert fd
would stop the duplicate and free the RAM.

Whether that helps or hurts turns on ONE unmeasured quantity: **how often an
expert read is served from the page cache rather than the device.** Both signs
are live:

- the engine's slot cache holds 69 of 256 experts a layer, and a 1019-token
  prefill needs essentially all 256, so the slots thrash and the same expert
  bytes are read repeatedly within one prefill. If those re-reads HIT the page
  cache, `F_NOCACHE` sends them all to the device and makes things worse.
- but the re-read DISTANCE is a full pass over 148.77 GB, 1.09x RAM and far more
  than the free part of it, so by the time a pass returns to layer 0 the cache
  should have been overwritten. Then the re-reads already miss, `F_NOCACHE`
  loses nothing, and the RAM it frees is a real lever -- which would also give
  round 20's 90 GB regression its mechanism.

Round 25's 1.58x warm-versus-cold was measured BETWEEN runs on the 39.7 GB
seeding phase, which fits in RAM. It says nothing about hits WITHIN a 148.77 GB
prefill, and must not be carried over as if it did.

## Design

Counters in `pread_span` -- always on, they are a few relaxed atomics against a
read that takes milliseconds -- reporting every 4096 taken calls, NOT at the end
of a phase. Round 23 lost a whole round by printing at a phase end that the
served prefill path never reaches; a periodic line cannot fail that way.

Per read: bytes, elapsed nanos, and the 4 MiB bucket of its offset in a bitmap,
so distinct regions are counted exactly. Reported: total reads, distinct
regions, their ratio, and mean per-read MB/s.

Mean per-read bandwidth is the discriminator, and it is sharp: one 4.46 MB slice
at the device rate is ~7 ms, the same slice from the page cache is well under
0.5 ms. Device-like and cache-like differ by more than an order of magnitude, so
no careful statistics are needed to tell them apart.

## Prediction

This is a LEVEL round, so magnitude and delta are both LEVELS -- the rule
adopted after round 24 recorded a level against a difference and earned a
magnitude_miss on units alone.

- metric: mean per-read bandwidth inside `pread_span` during a 1019-token
  prefill. magnitude **550** MB/s, realised band 350-800.
- that is DEVICE-like, against a cache-like alternative an order of magnitude
  higher. Predicting device-like means predicting that page-cache hits are RARE
  within a prefill, hence that `F_NOCACHE` is nearly free and the ~40 GB it
  frees is worth a round.
- secondary, not the scored metric: re-read factor **about 4**, from one pass per
  prefill chunk over a layer's experts.
- falsifiers:
  - mean bandwidth above 5000 MB/s: the page cache IS serving the re-reads.
    Candidate (b) then INVERTS -- the lever is more page cache, not less, and
    `F_NOCACHE` must not be written. Round 20's regression would then need a
    different mechanism, and the one I have been carrying since round 24 is
    wrong.
  - re-read factor at or below 1.1: no thrashing, so my model of the slot cache
    is wrong and the 69-of-256 reasoning behind three rounds needs rebuilding.
  - no line prints: the counters are in the wrong function, and rounds 22-26's
    read-path analysis is built on code the prefill does not run.
  - distinct regions above 40960: the bitmap is too small or offsets are not
    file-relative, and the ratio is then meaningless rather than small.
- the KPI is read as a drift point only and is not this prediction's delta.
