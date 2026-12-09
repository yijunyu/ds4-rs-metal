# Round 86 — the matched instrument at the window, where the verdict turns

Round 85: the matched instrument (`llama-cli`) costs **10.9%** at an empty context — 7.067 against
the bench 7.930. Bench at depth 1024 was **6.507, a tie** with the 6.49 target. So the question that
decides the campaign's headline is whether the matched instrument at the window is above or below
target.

## The cost model, and what this round can and cannot test

Sampling and detokenisation are a **fixed time per token**, not a fixed fraction. In time:
126.1 ms → 141.5 ms at depth 0, i.e. **+15.4 ms per token**. Applied additively at depth 1024
(bench 153.7 ms): **169.1 ms → 5.91 tok/s**. A multiplicative 10.9% would give 5.80.

**Those two differ by 2% and this arm's spread is 7%, so this round CANNOT separate them, and I am
not claiming to.** Round 85 measured that spread precisely so that this limit could be stated before
the measurement rather than discovered in it. Five runs instead of three, because three was recorded
as the minimum rather than enough.

## Prediction

**5.9 tok/s, band [5.5, 6.3] — BELOW the 6.49 target.** Confidence **0.65**, higher than recent
rounds because both cost models agree on the verdict even though neither can be distinguished: 5.8
and 5.91 are each about 10% under target, and the arm would have to run 7% *above* its own predicted
mean to reach 6.49.

| outcome | reading |
|---|---|
| **F1 5.5–6.3, below target** | **the tie at the window is an artefact of the unmatched instrument.** The honest headline becomes: the target is met only on a nearly empty context, and even there only on the mean, with the floor a tie |
| **F2 above 6.49** | the instrument cost shrinks with depth, which neither cost model predicts, and the tie survives matching |
| **F3 below 5.2** | the cost grows with depth — sampling is not depth-independent, and something in the matched path scales with the cache |
| **F4 spread above 15%** | the instrument is too noisy for a verdict at all at this depth, and the honest answer is that five runs do not settle it |

**F1 is the expected branch and would make the campaign's answer strictly worse.** F4 is the one I
would least like and must report if it happens: an instrument that cannot resolve the question is a
result about the instrument, not about the model.

Five standalone `llama-cli` runs on a ~1024-token prompt, same placement, asserting a non-empty
rate line and failing non-zero without one — because the first attempt at round 85 produced three
empty runs and still exited 0.
