# Round 28 - the decode expert half stops paying one host round trip per expert

Written 2026-12-13, before the edit. Round 27 lifted the 1,024 guard and produced
the first served KPI on the frozen protocol: steps 4,491.30 / 5,437.33 / 5,581.25 ms,
median 0.184 tok/s against 6.49. The warm-up's first decode step was 13,845 ms, so
the cold expert read - not the position count - is what the step pays; the 128-step
averages then ran 4.5-5.6 s.

## What the decode step does today

`Inkling2DecodeSession::feed` is host-mediated: every stage is one Metal dispatch
followed by a full read-back. The expert half is the worst case of this shape:

- for each of the 8 selected experts the mmap slice is copied into a **fresh Metal
  buffer** with `new_buffer_with_data` (10.5 MB per expert, ~4.0 GB per token, plus
  16 large allocations and their frees per layer), although the bytes are already
  resident in the model's mmap and the 384-slot cache holds them by `(layer, expert)`;
- each expert's three kernels (`gate_up`, `situ`, `down`) are committed and waited
  **one at a time**: 24 command buffers per layer, 1,152 per token.

Round 26's prefill already batches 8 experts into one command buffer via
`Inkling2DecodeRunner::encode`, and the GLM5 path in this crate already binds
weights with `new_buffer_with_bytes_no_copy` over the model mmap (the same
mechanism the round-6 comment records as bit-identical). The decode path uses
neither.

## The round

1. `feed`'s expert loop binds each expert slice with `new_buffer_with_bytes_no_copy`
   instead of `new_buffer_with_data`; the existing 384-slot `(layer, expert)` cache
   and its eviction order are unchanged (a hit now saves a registration, not a copy).
2. All 24 expert kernels of a layer are encoded into **one command buffer** and
   read back after a single `commit`/`wait`. Kernel order and arithmetic are
   unchanged.
3. Add a separate `kernels` counter (encoded dispatches) beside `dispatches`
   (command buffers) and print the decode-side expert hits/misses and dispatch
   totals at generation end under `INKLING_EXPERT_STATS`, so the reader's log
   carries the breakdown the next round needs.

## Predictions, with the witness that decides each

P1. **Correctness is unchanged.** The 12-position session walk stays at
    rel <= 5e-5, cosine >= 0.999999, argmax equal, finite logits; the 8-token frame
    returns the identical four tokens. Witness: `inkling2_probe --metal-session`
    and the served frame.

P2. **The step falls into 4.2-4.7 s and the KPI into 0.213-0.238 tok/s.**
    Basis: 4.0 GB/token of mmap->buffer copy at 8-15 GB/s is 0.27-0.50 s, and
    1,104 fewer commit+wait round trips at the measured 0.5-0.7 ms each is
    0.55-0.77 s; together 0.8-1.3 s off the 5.437 s median. Witness: the reader's
    three `step(engine)` values and its last line.

P3. **Every request stays inside the 3,600 s HTTP budget.** Prefill is untouched
    (1,553-1,806 s); decode at <= 4.7 s x 128 = 602 s gives <= 2,408 s per request.
    Witness: four `ds4-profile:` lines, exit 0.

P4. **The decode-side counters name the term.** The printed decode expert hit rate
    is 30-50% (the 384-slot global LRU is 8 slots per layer; round 5 priced that
    shape at 38.4%) and the command-buffer count per token is ~1,900-2,300 before,
    ~800-1,200 after, with kernels unchanged at ~2,000-2,400. Witness: the
    `INKLING_EXPERT_STATS` block after generation.

## Falsifiers

- F1: the reader prints 0.184-0.190 (a step < 3% lower) - the copy and the waits
  are not the term, and the next round must instrument the step's stages instead.
- F2: the probe or the 8-token frame changes - the no-copy binding or the merged
  encoder changed the arithmetic; revert and re-price.
- F3: a reader exit 3 (timeout, transport, bind) - the protocol did not finish.
- F4: the step lands below 4.2 s - the direction holds and the magnitude band is
  refuted low; record the band, not a new mechanism.

## What this round does not claim

Not the target: 0.213-0.238 is still 27-30x below 6.49. Not a prefill change. Not
a cache-size change: the 384-slot budget and the layer-major prefill are untouched,
and round 7's f32-residency result is the standing reason not to buy hits with RAM.
