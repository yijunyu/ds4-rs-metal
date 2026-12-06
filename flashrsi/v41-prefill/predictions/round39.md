# v41-prefill round 39 -- prediction (written before measuring, 2026-12-06)

Is the ~568 s the **pool mutex**, which sits in the second gap the instrument cannot see?

## Why this candidate, and why the previous one died

Round 39's first candidate was `flatten_router_output_k`: for each of K=1018
positions it calls `end_shared_compute_enc_force()`, creates a **new blit
encoder**, and copies **24 bytes**. At 43 layers that is **43,774 encoder
creations** -- exactly the shape of a host-bound stage with an idle GPU.

**It is dead code here.** `decode_runner.rs:2118` defaults **nine** fast-stack
flags to "1" when unset, `DS4_CHUNK_BATCH_ROUTER` among them, so `batch_router`
is true and the batched `encode_router_finalize_flat_k` runs instead. Caught
before claiming it -- the same trap as the 4.5x chunk lever, which was read off
an "(opt-in)" comment while defaulting code said otherwise. **Third time this
campaign: read the gate, not the comment.**

A real finding falls out of that: **all nine flags are already on**. There is no
forgotten switch on this engine, and no round should go looking for one again.

## The arithmetic that names this round's candidate

| | |
|---|---|
| `4_ffn_moe` / 86 binds | **6.9 s a layer** |
| GPU in the same layer | **38 ms** |
| 3.42 GB / ~490 MB/s | **7.0 s a layer** |

6.9 s ~= 7.0 s. The main thread still paces with the prefetch's disk read -- but
**not** through `h.join()`, measured at 0.0 s over 86 binds.

`chunk_pool_bind` acquires `pool.lock()` immediately after the join, and the
prefetch thread **holds that same mutex for the whole of its fill**
(`if let Ok(mut p) = npool.lock()`). Acquisition sits **after the join and before
`t0`** -- a second gap invisible to both ends of the existing instrument.

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: summed `pool.lock()` acquisition as a fraction of `4_ffn_moe` wall.
  magnitude **0.80**, band 0.50-1.00.
- secondary, a replication not a prediction: the hit rate should stay near
  **0.50** (21/43 and 43/86 so far). A third and fourth point at exactly one half
  would make the parity pattern worth its own round; a drift away from 0.50 would
  mean the first two points were an artefact of a short run.
- falsifiers, meanings fixed now:
  - **lock-wait below 0.20**: the time is in none of the four places now measured
    -- GPU (3.29 s), fill (23.1 s), join (0.0 s), mutex. It is then inside the
    MoE encode proper, and the next step is clocks within
    `encode_moe_chain_mm_qx_k` itself, **not** the router flatten, which this
    round established is dead under `batch_router`.
  - **lock-wait above 0.50**: the main thread paces with the prefetch through the
    mutex, and the defect is nameable -- the pool lock is held across a multi-second
    fill, so a "background" prefetch serializes against the consumer it exists to
    get ahead of. The 50% hit rate would then be a symptom of the same thing.
  - **the 6.9 s ~= 7.0 s match turning out to be coincidence**: possible, and this
    round is what tells the difference. Two numbers agreeing to two significant
    figures is not a mechanism; a clock on the suspected path is.
- not claimed: that this is the cause. **Three mechanisms have now been named and
  falsified in this campaign** -- duty cycle, pool fill, prefetch join -- and one
  was retracted before measurement. The pattern is that this engine's host time
  keeps being somewhere other than where the structure suggests. **The mutex is a
  hypothesis with a clock on it, and the falsifier above says what to do when it
  is wrong.**
