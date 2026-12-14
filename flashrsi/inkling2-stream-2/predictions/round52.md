# Round 52 - is the per-dispatch floor a virgin page? An offline witness for round 51

Written 2026-12-14, before the code change and before the measurement.

Numbered 52. A parallel session holds round 51, which names this mechanism and
proposes to test it by changing the engine and running the two-hour reader. This
round tests the same mechanism **offline in about a minute, with no model, no
server and no lease**, in this session's own bench binary. It touches no file
the other session has open.

## The mechanism, as round 51 states it

> "The bench hands the GPU buffers it allocated once and wrote repeatedly. The
> engine calls `new_f32` 1,152 times per token for the expert half alone (3
> buffers x 8 experts x 48 layers) ... every one of those is a fresh `MTLBuffer`
> whose pages have never been written. The GPU writes into them inside the
> command buffer, so the zero-fill and the page faults land on the GPU's
> timeline - which is exactly where the table measures."

It is the best-supported mechanism the campaign has: it is the only one that
explains why `mix_apply` at 0.268 ms and `conv_taps` at 0.286 cost the same as
each other while doing 4 MB and 40 KB of arithmetic, and it survives round 50,
which closed the cache explanation.

**It is also testable without the engine**, because the bench's output buffer is
allocated once and reused - the exact difference round 51 names.

## Why this is worth a round of its own

Round 48 spent a full lease to discover its premise was wrong. Round 51's change
is a buffer pool threaded through the whole decode path; if the mechanism is not
the cause, that is a day of engine work and a two-hour reader spent on nothing.
Four arms in this bench answer whether a virgin page costs what the table shows,
and they cost about a minute. If the mechanism holds, round 51 proceeds with a
measured size for its effect instead of a hypothesis; if it does not, round 51
is cancelled before it is written.

## The change

Four arms in `expert_matvec_bench`, same shipping `expert_matvec_iq2xxs_s8`,
same SEL dispatches per command buffer, same 43.8 MB of weights read, same
weight buffers (allocated once, as round 50 established is not a cache effect).
**Only the destination buffer changes**, and it is sized as the engine's own:
`rows x 4 = 18,432 B`, which is what `new_f32` returns for a gate_up output.

| arm | destination |
|---|---|
| A1 | one buffer, allocated once, reused every call - round 50's baseline |
| A2 | a fresh `new_buffer` per dispatch, never touched by the host: the GPU writes virgin pages. **This is the engine's shape.** |
| A3 | a fresh `new_buffer` per dispatch, host-memset before encoding: allocation paid, but the pages are warm when the GPU writes them |
| A4 | one buffer reused, but `SEL` fresh buffers allocated per call and never bound: allocation cost alone, off the GPU's timeline |

A2 against A3 isolates the claim exactly - both allocate, only one hands the GPU
a page nothing has written. A4 against A1 prices the allocation by itself. A3
against A1 prices a warm fresh page.

## Predictions, with the witness that decides each

P1. **A virgin destination page costs the dispatch floor.** A2 is **>= 2.0x
    slower than A1**, i.e. >= 2.3 ms against the 1.16 ms baseline. Witness: the
    printed ms per command buffer.

P2. **The cost is the first touch, not the allocation.** A3 lands within **25%
    of A1**, and A4 within **10% of A1**. If the cost were allocation, A3 and A4
    would carry it too.

P3. **The size matches the engine's floor.** The A2 - A1 difference, divided by
    SEL, is **0.15-0.45 ms per dispatch**, bracketing the 0.268-0.352 ms that
    round 44's `mix_apply`, `conv_taps` and unnamed tail rows show. Witness: the
    printed per-dispatch delta.

P4. **Numerics are unaffected**: A1, A2 and A3 agree bit-exactly on the rows
    they compute (A4 writes the same buffer as A1 and must match it exactly).

## Falsifiers

- **F1**: A2 is within 25% of A1. A virgin page is not the floor, round 51's
  mechanism is refuted before it costs a lease, and the per-dispatch constant
  needs another explanation.
- **F2**: A2 is slow but A3 is slow by a similar amount (both >= 1.8x A1). The
  cost is allocation, not first touch, and round 51's pool still fixes it - but
  for a different reason than it states, and its prediction bands are wrong.
- **F3**: A4 is >= 1.5x A1. Allocation alone is on the measured path even when
  the buffer is never bound, which would mean the bench's own timing window is
  not what it is documented to be, and every rate this bench has reported needs
  re-reading.
- **F4**: any arm disagrees numerically or is self-unstable. That arm is void and
  is reported void.

## What is NOT claimed

No KPI claim; the engine is untouched and the KPI carries at round 43's 0.491.
This round does not measure the engine, does not validate round 51's pool, and
does not say that fixing the floor reaches any particular tok/s - the replan's
round-trip ceiling of 2.3-3.0 tok/s already bounds that, and a floor made of
page faults rather than queue latency would **lower** that ceiling's cost, not
raise the target's reachability. It answers one question: does handing a Metal
kernel a page nothing has written cost what the engine's cheapest rows show.
