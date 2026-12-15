# Round 60 - stop re-uploading static weights, and time what the host still spends

Written 2026-12-15, before the code change and before any measurement.

Numbered 60: 59 is recorded (`82512dd`), and no prediction file above 59 exists.

## What round 59 left

Round 58's steady-state run leaves **276 ms a token outside every command-buffer
wait**. Round 59 priced the two objects the loop churns:

| object | per token |
|---|---:|
| ~2,500 `new_buffer` / `new_buffer_with_data` | 0.011-0.021 s |
| 1,235 command buffers and encoders (creation + encoding) | 0.035 s |

so Metal is **0.046-0.056 s** of the 0.276, and the rest - **~0.23 s** - is CPU
work inside the layer loop. Round 59 named the suspect without measuring it:
`densify()`, `norm()`, `conv()`, `clip()` and `attn()` each call
`f32_buf(&self.device, w)` on a slice that is a **field of the layer struct** -
`w.router`, `w.kproj`, `w.vproj`, `w.sink`, `w.ffn_norm`, `w.rel_bias`,
`w.q_clip` - so every token re-copies the same static weights into fresh Metal
buffers. `w.router` alone is `ne x d` f32 a layer, and the GPU reads 0.340 GB of
router weights a token.

## The change

Two things, and the second is what makes the round worth taking:

1. **Hoist the uploads.** A `wbuf()` that memoises a weight slice by
   `(pointer, length)` for the runner's lifetime, used at the five sites whose
   argument is provably a layer field rather than an activation. `kc`, `vc`, `q`
   and `rel` in `attn` stay fresh buffers: they are the KV cache and per-token
   activations, and a pointer-keyed cache on them would be a correctness bug,
   not an optimisation.
2. **Time the host side instead of inferring it.** `wbuf()` and `act_buf()`
   accumulate seconds and call counts, `read()` accumulates its own, and the
   stats line will print them, so the 276 ms is attributed rather than
   re-estimated from call counts a third time.

## Predictions, with the witness that decides each

P1. **The per-token weight re-upload is 0.06-0.18 s** and falls to <= 0.01 s once
    memoised; the cache reports ~450 hits and ~450 misses over three runs (the
    misses are all in the first token). Witness: the two new counters.

P2. **Activation uploads are <= 0.04 s a token** - they are small and genuinely
    change every dispatch. Witness: `act_buf`'s seconds.

P3. **Readback is <= 0.06 s a token** - it is a `to_vec()` over shared memory,
    1,235 times. Witness: `read()`'s seconds.

P4. **The step falls by what the cache saves**: 1,135 -> 0.98-1.07 s, i.e. the
    KPI goes 0.881 -> 0.93-1.01. Witness: the frozen reader's median.

P5. **Nothing else moves**: the expert encoder stays at 4.3-5.1 ms per command
    buffer and the command-buffer wait sum stays 0.86 s per token, because every
    GPU dispatch and every wait is unchanged.

## Falsifiers

- F1: the weight cache saves <= 0.02 s a token. Then the 0.23 s is not weight
  uploads either, and the three new counters plus the residual
  (step - waits - uploads - readback) localise it in one run.
- F2: the KPI falls, i.e. <= 0.85. Then the change is *wrong*, not slow, and the
  first suspect is a memoised slice that does change per token.
- F3: the expert row or the wait sum moves materially with no dispatch removed.
  Then the cache altered the memory regime (it holds ~1 GB of weights resident
  that were previously transient) and the effect is not the one predicted.

## What this round can and cannot decide

It can price the last unattributed 20% of a token and, if P1 holds, take a fifth
of the gap between 0.881 and the 4.10 tok/s ceiling that free dispatch would
allow.

It cannot reach 6.49: the two remaining structural items are the 0.272 s of
commit-to-wait latency (round 59: 0.224 ms x 1,235) and the 0.86 s of command
buffer waits, and both need the per-layer chains fused so intermediates stay on
the device. That is the round after this one.
