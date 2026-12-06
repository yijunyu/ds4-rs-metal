# v41-prefill round 20 -- prediction (written before measuring, 2026-12-06 12:5xZ)

## What round 19 handed over

Round 19 failed its own test (three arms, no reader reading) but named the
mechanism: `DS4_MXFP4_MM_ID` is the ENABLING CONDITION for chunked MXFP4
prefill, not a tuning knob. Attribution is settled to the strength the effect
size warrants -- a same-day, matched-request-position 5.37x gap with the fault
line in the engine's own log -- so this round stops re-measuring attribution and
goes after the target.

## The lever, and the wrong comment that hid it

The reader's own header says:

> THE CODER ROUND READS THE SLOT COUNT, NOT A GIGABYTE BUDGET: it pins
> DS4_V41_EXPERT_CACHE itself (default 96) and ignores DS4_SSD_CACHE_GB, which
> is why every 'GB' point in the budget campaign measured the same 96 slots.

That is BACKWARDS for the path this reader forces. There are two different
expert caches:

- `DS4_V41_EXPERT_CACHE` (slots) -> `v41_bridge.rs:12985`, the V4.1 RESIDENT
  expert pool, on the non-streaming path.
- `DS4_SSD_CACHE_GB` (GB, default 40.0) -> `macos.rs:4289`, the SSD-STREAM
  expert cache: `total_slots = budget / per_expert`, `per_layer = total/43`
  clamped to [8, 384].

The reader forces `DS4_SSD_STREAM=1`, so the second one is in play and the first
is ignored. Every measurement this campaign has taken ran at the 40 GB default
-> 69 slots/layer, while the reader printed "(96 slots/layer)". The engine's log
has been saying 69 the whole time. 40e9 / (69 x 43) = 13.48 MB per expert, and
the printed 39.7 GB closes the arithmetic.

So `DS4_SSD_CACHE_GB` is a LIVE, UNTRIED lever on the measured path, and the
engine's own source records an operating point for it on this exact model and
this exact machine (`macos.rs`, popularity-seeding comment): 90 GB -> 156 of 256
slots per layer.

## Action

1. Correct the reader's false header claim and its false `(N slots/layer)`
   annotation: print the budget the measured path actually reads. The number's
   derivation -- `prefill=NNNNms` / 1019, `BASE_MS - per_tok` -- is UNTOUCHED.
2. Raise `V41_ROUND_CAP` 3000 -> 4200. Measured arithmetic: the flag-off arm
   needs bind 360 s + seed ~100 s + warm-up prefill 1556 s + measured prefill
   ~1560 s + 128 decode tokens at ~3.4 s = ~4010 s, so 3000 could not fit it by
   construction and round 19's A1 was doomed at the cap, not unlucky. A longer
   cap can only let a reading EXIST; it cannot lower a prefill, so it cannot
   flatter this round's number.
3. The runner pre-flights port 8800 before each arm and aborts the remaining
   arms rather than paying ~8 min of model load to die on bind -- which is what
   cost round 19 its B and A2 arms.
4. Measure one point: `DS4_SSD_CACHE_GB=90` (~155 slots/layer, 61% of 256
   experts pre-resident, against 27% today), flag on.

## Prediction

- magnitude **+354** (prefill ~202 ms/token), against today's +254.7 at 301.3.
- the model behind that number, stated so it can be wrong: a single 1019-token
  chunk touches each needed expert about once, so the cache cannot win by REUSE
  within a pass -- it wins only by how much of the routed set the popularity
  seeding already made resident. Misses fall 73% -> 39%, i.e. the streaming
  portion scales by 0.53. Taking streaming as ~70% of the 301.3 (211 ms) and
  compute as the rest (90 ms): 0.53 x 211 + 90 = 202 ms/token. If streaming is
  only half the cost the answer is 230 ms/token (+326); if it is 90% it is 180
  (+376). The band this round would accept as realised is +326..+376.
- A COROLLARY WITH TEETH, worth more than the point itself: this same linear
  model says the 409 target is UNREACHABLE by this lever alone. Hitting 147
  ms/token from 301.3 needs 0.47 x S = 154 ms, i.e. S = 328 > 301.3 -- more
  streaming cost than the whole measurement. So if +354 lands, the campaign
  still needs a second, different lever, and I am predicting that now rather
  than discovering it after banking a win.
- falsifiers, in order of what each would mean:
  - reads inside +225..+285 (no move beyond drift): the seeded fraction is NOT
    what prefill pays for -- a single chunk streams what it needs regardless of
    residency, and this cache is a decode-only lever. That is a clean negative
    and it redirects the campaign off the cache entirely.
  - reads over +409: the linear model is wrong in my favour. Do NOT bank it
    until the `seeded ... in Ns` line and the page-cache state are compared
    against round 18's, because a warm T7 Shield can supply the same win.
  - the swap canary moves (`sysctl vm.swapusage` used, or peak RSS over ~125 GB
    on this 137 GB box): the arm is VOID FOR CAPACITY, not a negative on the
    lever. 90 GB of expert cache on top of 6.85 GB of chunk pools and a 262144
    ctx may simply not fit, and a thrashing arm reads slow for a reason that has
    nothing to do with slot count. Name the ceiling and step down to 64 GB.
  - the reader returns nothing: record INCONCLUSIVE with a non-numeric delta,
    not "0". Three rounds today (16, 17, 19) recorded a `0`/`+0` delta for
    rounds that measured NOTHING, which crsi then scored as a magnitude_miss
    against a prediction no instrument ever tested. An absence of observation is
    not an observation of zero.
- method note carried from `crsi meta`: magnitude is ONE signed number. Eleven
  signals in this campaign are `unparseable_magnitude` because I wrote ranges
  and "+?" where a number belongs. The range above lives in the prose; the
  magnitude is +354.
