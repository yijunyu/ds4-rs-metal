# v41-prefill round 38 -- prediction (written before measuring, 2026-12-06)

Is the missing ~568 s of host time the **prefetch join**?

## What round 37 left

`4_ffn_moe` is 93-96% of the run and **99.4% host** (591.68 s host, 3.29 s GPU).
Round 37 falsified the pool fill as its cause: 93 fills, **23.1 s total**, at
**24-40 GB/s** -- unified-memory speed, so those are memcpys from the decode LRU,
not disk. That is 3.9% of the host time, against a predicted 85%.

The same reading found what the instrument could not see:

```rust
let join_t0 = ...;                       // added this round
if let Ok(mut g) = self.chunk_prefetch.lock() {
    if let Some(h) = g.take() { let _ = h.join(); }   // BLOCKING
}
...
if owner.load(..) != layer_idx { let t0 = Instant::now();   // DS4_POOL_TIMING starts HERE
```

**`DS4_POOL_TIMING`'s clock starts below the join**, so the wait on the background
prefetch thread was excluded from every pool figure ever reported -- and the
prefetch thread's own `fill_layer` is untimed too, the fill `eprintln` living only
in the synchronous branch. A stage measured at 99.4% host had its most likely
blocking point invisible to the only instrument aimed at it.

## Design

Two counters and one clock, reported under `DS4_POOL_TIMING` -- the flag round 37
**proved** prints on the served path. Reusing a proven flag removes the
unreached-instrument risk that cost rounds 32, 33, 35 and 36.

Printed **independently of the fill line**, which is the point: on a prefetch
**hit** the owner already matches, no fill happens and no `[pool]` line prints at
all, so counting fills cannot tell "the prefetch worked" from "the prefetch never
ran".

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: summed prefetch-join time as a fraction of `4_ffn_moe`'s wall.
  magnitude **0.80**, band 0.50-1.00.
- secondary, registered now: prefetch **hit rate 0.90**, band 0.70-1.00 -- a
  one-layer-lookahead double buffer should almost always be ready, since only 93
  of ~2 x 43 x (binds) needed a synchronous fill.
- **the tension this round exists to resolve.** Those two predictions pull
  against each other and I am recording that rather than hiding it. If the
  prefetch nearly always hits, the main thread should NOT be blocked long in the
  join -- yet something must account for 568 s. And `io busy` is only 17.2% of
  wall, whereas a thread blocked 568 s on disk reads implies ~45%. **At most two
  of {join is 80%, hit rate is 90%, io busy is 17.2%} can be true.** Whichever
  gives way is the finding.
- falsifiers, meanings fixed now:
  - **join below 0.20 of the stage**: the host time is in neither the fill nor the
    join, and the remaining candidates inside `encode_moe_chain_mm_qx_k_auto` are
    the GEMM encode itself and the `for kk in 0..k_positions` per-slot loops.
  - **join above 0.50 AND hit rate above 0.70**: the prefetch "hits" but the join
    still blocks, which can only mean the prefetch thread is started too late --
    a one-layer lookahead issued at bind time cannot cover a 7 s fill. That would
    be a real, nameable defect rather than a tuning knob.
  - **hit rate below 0.30**: the prefetch is not working at all and the double
    buffer is decorative.
  - `binds` not a near-multiple of 43: the pass structure is not what I think and
    the per-pass byte accounting (148.77 GB) is wrong again.
- not claimed: that any of this is reducible. Two mechanisms have now been named
  and falsified in this campaign (duty cycle, pool fill) and one named and
  retracted before measurement (the 4.5x chunk lever). **The join is a candidate
  with a clock on it, nothing more, until this round returns.**
