# Round 67 prediction — CORRECTING round 66, and the experiment that decides the campaign

## The flaw in round 66, stated before any new measurement

Round 66 claimed the flat per-layer time "needs no model" and read it as a **serial floor**.
That was wrong as reasoning. **Per-layer time = total time / layers**, and total time =
bytes / achieved rate, so "per-layer time is flat at 5.12 ms" is **arithmetically the same
statement** as "achieved rate is flat at 24.9 GB/s". It is not evidence for a floor; it is one
of two readings of one set of numbers.

| threads | per-layer ms | equivalent achieved GB/s |
|---|---|---|
| 1 | 14.62 | 8.7 |
| 8 | 5.24 | 24.5 |
| 16 | 5.12 | 24.9 |
| 32 | 5.27 | 24.2 |
| 48 | 5.52 | 23.1 |
| 80 | 7.76 | 16.4 |

And **the byte reading fits the curve better**: it is an ordinary saturation at 8 threads with
contention degrading it past 32. The fixed-overhead-plus-parallel-work family was already shown
not to fit three points.

The two readings differ by 1.6x and **straddle the target**:

| reading | implied Small tok/s | vs target 6.49 |
|---|---|---|
| fixed cost per LAYER (round 66's claim) | 4.07 | **misses** |
| cost per BYTE (fits the curve better) | **6.47** | **essentially at target** |

So round 66's ceiling is withdrawn as a *conclusion* and demoted to one of two live hypotheses.
The campaign's headline answer now hinges on which it is.

## The discriminating experiment

**Same host, same quant family, same LAYER COUNT, different bytes.** `Qwen3-4B-IQ4_XS` is
2,270,752,032 B against the 8B control's 4,581,287,744 B -- **almost exactly half the bytes with
the same 36 layers.** Qwen3-14B was rejected because it has 40 layers and would vary depth and
size together.

| hypothesis | predicts 4B at 16 threads |
|---|---|
| fixed cost per layer | **5.4 tok/s** -- the SAME as the 8B, since layers are the same |
| cost per byte | **11.0 tok/s** -- twice the 8B, since bytes are halved |

- **F1a** 4B measures within 15% of 5.4 -> **per-layer cost dominates**, round 66's reading is
  right after all, and the implied Small rate is ~4.1 tok/s: the target is missed on this host.
- **F1b** 4B measures within 15% of 11.0 -> **per-byte cost dominates**, the implied Small rate
  is ~6.5 tok/s, and the target is live. The transfer then buys a real chance rather than a
  measured ceiling.
- **F1c** between, say 7-9 -> both costs are material; fit both terms with three model sizes
  before claiming either, which would need the 14B after all.

## The bias runs one way, which is why this is worth doing cheaply

The 4B is 2.115 GiB against a **560 MiB L3**, so up to a quarter of it could stay cached and
inflate the apparent byte rate. **Cache can only help F1b.** Therefore a flat result near 5.4 is
**conclusive for F1a**, while a fast result near 11.0 is suggestive but confounded. The asymmetry
is acceptable because the hypothesis this campaign has been leaning toward -- the pessimistic one
-- is the one that can be conclusively confirmed, and the optimistic one cannot be confirmed by
this experiment alone.

**Prediction: F1a, with confidence 0.55.** Reasoning: decode reaches only 24.9 GB/s where memcpy
reaches 103 GB/s at the same 8 threads, so whatever binds is not DRAM; and a per-layer cost is
the natural shape for something that binds at 8 threads and then degrades. But the confidence is
barely above a coin because the curve fit argues the other way, and that disagreement is the
whole reason to measure instead of reason further.

## Independent check to run on arrival

The 4B's **layer count must be read from its own metadata**, not assumed from the model name. If
it is not 36, the experiment is not the controlled comparison it was designed as and the
arithmetic above must be redone before any verdict.

## Cost, accounted

2.115 GiB at the shared ~5 MB/s ceiling, split with the transfer, is about 16 minutes of wall
clock and roughly 8 minutes added to the transfer's remaining 5.3 hours.
