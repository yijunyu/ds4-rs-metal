# Sampled slice residency is neither the mechanism nor a valid instrument for it

Records only. No measurement, no round claimed, no code changed. Written
2026-12-14 while round 46's reader holds the device.

Round 45 closed the kernel-side explanation for the engine's 6-8x on the expert
matvec (37 GB/s standalone against 4.45-6.13 GB/s in the engine). Round 47's
provisional sweep closes no-copy binding, page alignment and file mapping. That
left **page residency** as the last named candidate, and round 47's falsifier F2
says so explicitly. This note tests it against the records already in the SIM,
before any device time is spent on it.

## Every residency / step pair the SIM holds

Extracted from `sim.json` by walking for any object carrying both a
`residency_pct` or `resident_pct` and a `step_ms`.

| round / run | sampled residency | step_ms | hits | misses | pinned |
|---|---:|---:|---:|---:|---:|
| 32 req 1 | 68.1% | 12,766.58 | 5,414 | 3,802 | - |
| 32 req 2 | 75.8% | 8,170.21 | 5,420 | 3,796 | - |
| 34 curve @14 tok | 71.9% | 5,440.09 | - | - | - |
| 34 curve @1,135 tok | 81.0% | 5,087.18 | - | - | - |
| 34 curve (third) | 83.9% | 14,877.44 | - | - | - |
| 37 req 1 | 72.0% | 10,499.66 | 5,414 | 3,802 | 38.0 GB |
| 37 req 2 | 65.6% | 11,543.03 | 5,414 | 3,802 | 38.0 GB |
| 41 req 1 | 81.4% | 6,640.14 | 5,512 | 3,704 | 37.0 GB |
| **41 req 2** | **93.0%** | **1,995.05** | 9,216 | 0 | 37.0 GB |
| 42 run 1 | 44.7% | 4,577.04 | 42,591 | 6,561 | 69.0 GB |
| 42 run 2 | 13.8% | 2,778.34 | 49,152 | 0 | 69.0 GB |
| 43 req 1 | 62.8% | 4,479.62 | 42,591 | 6,561 | 69.0 GB |
| **43 req 2** | **15.7%** | **2,035.76** | 49,152 | 0 | 69.0 GB |
| 43 req 3 | 21.3% | 1,911.26 | 49,152 | 0 | 69.0 GB |

## The hypothesis does not survive the table

**Directly**: round 41's second request sampled **93.0%** resident and stepped
**1,995.05 ms**; round 43's second request sampled **15.7%** and stepped
**2,035.76 ms**. A sixfold difference in residency moves the step by 2.0%. Both
served every draw from the pinned tier with zero misses and zero slice reads, so
the comparison is like for like on everything the step depends on.

**And the sign is wrong**: inside every round the COLD request has the HIGHER
residency and the SLOWER step (44.7% / 4,577 ms, 62.8% / 4,480 ms, 81.4% /
6,640 ms) while the warm one has the LOWER residency and the FASTER step (13.8%
/ 2,778, 15.7% / 2,036, 21.3% / 1,911). If faulted pages cost time, this is
backwards.

## Why the instrument reads backwards

`sampled_resident_pages` `mincore`s the model mmap for the slice **about to be
drawn**, every eighth draw. In a warm request the pinned tier answers every draw
out of a Metal buffer, so the engine never reads those file pages - and the OS,
under 69 GB of pinned experts plus the rest of the model, evicts them. What is
resident is the pinned copy, which the probe does not look at; what the probe
looks at is a mapping the warm path has stopped using. **A falling number there
is evidence the pin tier is working, not evidence the GPU is faulting.**

So the figure cannot be used either way: it does not support the residency
hypothesis, and a high value would not have refuted it.

## What this leaves

If round 47's clean re-run confirms F2, then every named candidate for the
engine's 6-8x is closed: the kernel (round 45), no-copy binding, page alignment
and file mapping (round 47), and residency (this note). The differences that
remain between round 45's bench and the engine's `expert_encoder` command buffer
are structural, and two of them are measurable with the same bench:

1. **The command buffer carries 24 dispatches, not 8.** The engine encodes
   8 x (gate_up, `situ_pair`, down) onto one serial encoder, so 24 implicit
   barriers drain the pipeline where the bench's 8 drain it eight times.
2. **`situ_pair` is 2,304 threads - nine threadgroups on a 64-core GPU** - and
   eight of them sit between the large dispatches, each behind a full barrier.
3. **Twenty-four fresh Metal buffers per layer-token.** `xb`, and `g_buf`,
   `h_buf`, `y_buf` per expert, are created inside the loop: 1,152 allocations
   per token, each a new mapping the GPU first-touches.

The discriminating experiment is cheap and does not need the model: time the
engine's exact 24-dispatch shape with buffers created per iteration against the
same 24 dispatches with buffers allocated once and reused. That separates
allocation churn from dispatch count, and both from the weights - which round 45
already showed move at 37 GB/s when nothing else is in the way.
