# Round 84 — the per-layer pattern is IN the file, and it makes a sharp forward prediction

## The fact, read from the GGUF rather than inferred

`inkling2.attention.sliding_window_pattern` is a 48-entry bool array:
**40 windowed, 8 global, as five-windowed-then-one-global repeating eight times.**
Global share **8/48 = 1/6** exactly. (Also present: `rel_extent_swa = 1024`,
`attention.relative_extent = 1024`, `relative_length = 16`, and a per-layer shortconv.)

## A correction to round 83's framing, which was mine

Round 83 argued the shape from "windowed layers plateau, global layers keep growing". The
architecture is **richer than that**: it is hybrid attention + relative attention + short
convolution, every layer carrying all three (`build_inp_mem_hybrid_iswa_rel`), and **relative
attention's extent is also 1024**. So there is more than one mechanism capping at 1024 and the flat
part is not necessarily the global-layer share alone. The round-83 shape claim stands as a *shape*;
its *attribution* was narrower than the structure warrants.

## A post-hoc check, labelled as one

Converting round 83's rates to time per token: slope **+27.58 ms per 1024 tokens below** the window
(all 48 layers growing), then **+6.24** over 1024-2048 and **+3.61** over 2048-4096. Ratios to the
below-window slope: **0.226** and **0.131**, against **1/6 = 0.167** from the layer count.

Order and direction right, magnitude within about a quarter -- **but I computed 1/6 after seeing
those slopes, so this is consistency, not prediction, and it earns no credit.** Worse, the two
above-window intervals **disagree with each other**, so three depth points do not pin a two-slope
model and "the above-window slope" is not yet a well-defined quantity.

## The forward prediction — the slope, not the rate

If 8 of 48 layers carry the growth past the window, the per-layer below-window slope of
**27.58/48 = 0.5745 ms** per 1024 tokens gives an asymptotic slope of **8 x 0.5745 = 4.60 ms** per
1024 tokens. Continuing the measured 2048-4096 slope instead would give **3.61**.

**Measuring d=8192 discriminates them.** From 167.14 ms at d=4096:

| model | slope 4096->8192 | d=8192 rate |
|---|---|---|
| **structural (8/48 of the below-window slope)** | **4.60 ms/1024** | **5.39 tok/s** |
| empirical continuation of 2048-4096 | 3.61 ms/1024 | 5.51 tok/s |

**Prediction: d=8192 at 5.45 tok/s, band [5.2, 5.8]** — the band deliberately covers both, because
the rates barely separate; **the discriminating quantity is the SLOPE, predicted 4.60 against a
continuation at 3.61.** Confidence **0.5**.

| outcome | reading |
|---|---|
| **F1 slope approx 4.6** | the layer count predicts the cost quantitatively, and 2048-4096 was still transitional. The strongest mechanism result the campaign would have |
| **F2 slope approx 3.6** | the slope is stable and the structural model **over-predicts by a quarter** — consistent with the global layers' KV being only part of a per-token cost that also carries MoE and shortconv work that does not grow |
| **F3 slope below 3** | something is still capping past 4096 that none of this accounts for |
| **F4 slope above 6** | growth is accelerating, which no part of the declared structure predicts, and would point at capacity rather than arithmetic |

Three standalone invocations at `-d 8192`, same configuration, load read before each.
