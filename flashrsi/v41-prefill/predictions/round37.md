# v41-prefill round 37 -- prediction (written before measuring, 2026-12-06)

Is the 591.68 s of host time the **expert pool fill**?

## The chain, read from the source rather than guessed

    DS4_SSD_STREAM=1  ->  use_mm_id = true,  use_fused = false
      -> encode_moe_chain_mm_qx_k_auto
        -> state.chunk_pool_bind(layer_idx)
          -> owner != layer_idx  ->  p.fill_layer(qew) / fill_layer_from_lru

`use_fused = moe_k_path == Some("fused") && !ssd_stream`, and the harness sets
`DS4_SSD_STREAM=1`, so **`use_fused` can never be true here** -- which is why
round 36's `MOEEXP` instrument sat on an unreached branch. Caught by reading the
condition at ten minutes rather than by waiting thirty for an empty log.

**The pool holds ONE layer.** So a 43-layer pass refills it 43 times, 3.46 GB each
= 148.77 GB of expert bytes materialised per pass.

## Instrument: the ninth existing flag

`DS4_POOL_TIMING` prints, per layer:

    [pool] L{n} fill {GB} GB in {s}s = {GB/s}

Ninth `DS4_*` flag this campaign has found rather than written
(`DS4_SLAB_NOCACHE`, `DS4_V41_COST`, `DS4_CHUNK_KPROF`, `commit_wait_gpu_us`,
`DS4_LAYER_PROF`, `DS4_KERNEL_PROFILE_FINE`, `DS4_LAYER_PROFILE`,
`DS4_MOE_EXPERT_PROFILE`, now this). It measures GB and seconds **directly**, so
the derived 251 MB/s below is only a prior, not an input.

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: summed `[pool]` fill time over one chunk pass as a fraction of
  `4_ffn_moe`'s wall. magnitude **0.85**, band 0.60-1.00.
- secondary, recorded now so it cannot be fitted later: per-layer throughput
  **0.25 GB/s**, band 0.15-0.40. Derived as 148.77 GB / 591.68 s = 251 MB/s,
  which also sits in the 212-230 MB/s band that the per-read means have been
  showing all campaign -- while the device itself gives 958-972 MB/s.
- the consequence if both land: the "490 MB/s" this campaign called a device rate
  for ten rounds is **the pool-fill rate**, and the device is roughly 4x faster
  than the thing that was being blamed.
- falsifiers, meanings fixed now:
  - **fill sum below 0.40 of the stage**: the host time is NOT the pool fill. The
    mechanism is wrong and the next target is the GEMM encode path rather than
    the fill.
  - **throughput at or above 0.9 GB/s**: the fill runs near device speed and the
    time is elsewhere; the 251 MB/s prior was arithmetic on a mid-run dump.
  - **more than 43 fills per pass**: the pool is thrashing -- refilled more often
    than once per layer -- which would be a larger finding than the fill rate
    itself, because 43 is the floor and anything above it is repeated eviction.
  - fewer than 43: some layers are served from a resident pool and the per-pass
    byte count is not 148.77 GB.
- limitation stated up front: `chunk_pool_bind` has **two** fill paths,
  `fill_layer_from_lru` (a copy from the decode LRU) and `fill_layer` (an SSD
  pread), and `DS4_POOL_TIMING` does not say which ran. Their throughputs should
  differ a lot. `DS4_POOL_VERIFY` distinguishes them but I am not enabling it in
  the same round -- one thing at a time, which is the rule that kept round 36's
  failure cheap.
- not claimed: that the fill is avoidable or that it can be made faster. This
  round only asks whether it IS the time.
