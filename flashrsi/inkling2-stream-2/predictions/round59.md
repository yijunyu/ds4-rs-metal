# Round 59 - the 0.276 s of host time a token, priced per buffer creation

Written 2026-12-15, before the code change and before any measurement.

Numbered 59: 58 is recorded (`c72dd17`), and no prediction file above 58 exists.

## The largest unattributed term

Round 58's run 2 is the first steady-state measurement with everything resident:

| | per token |
|---|---:|
| `step(engine)` | 1,135.03 ms |
| of which command-buffer wait | 859 ms |
| **host side, outside every wait** | **276 ms (24%)** |

Every wait is now priced: the expert encoder is at the resident rate, and the
per-commit floor is visible in the footprint of the small kernels - `conv_taps`
0.346 ms, `scale_clip_rows` 0.332, `mix_weights` 0.428, `rms` 0.341,
`mix_apply` 0.313, `sigmoid_mul` 0.303 - each carrying kilobytes.

The 276 ms is not readback: `read()` is a `to_vec()` over a shared buffer, a
~2 us memcpy. What the decode loop does per dispatch is **create Metal buffers**:
`project()` allocates an input buffer and an output buffer per call, `conv()`
three or four, `densify()` three. With 1,235 dispatches a token that is roughly
**2,500 `new_buffer` / `new_buffer_with_data` calls**, and 276 ms / 2,500 = 110 us
per call.

Round 51 tried a scratch pool and round 52 refuted it - but round 52's bench
timed the **GPU-side** cost of writing into a fresh destination (0.008 ms per
dispatch, 1.06x). It never timed the **host-side** call, which is a different
object and was never measured.

## The measurement

A standalone binary with no model and no kernels: the Metal device is asked for
2,500 buffers at the engine's sizes, three arms per size, three repetitions,
median:

- **A** `new_buffer(18,432 B)` allocated and dropped each iteration - the
  engine's `new_f32(2*dexp)` pattern, 2,500 times a token.
- **B** `new_buffer_with_data(18,432 B)` - the engine's `f32_buf` pattern, which
  also copies the activation.
- **C** eight preallocated buffers, reused 2,500 times with a memcpy - what a
  per-size allocator cache would cost.
- **D** arm A at 4,608 B, 18,432 B and 36,864 B, to see whether the cost is a
  latency or a size.

Arm A also runs once with every buffer held alive, so the difference between
"Metal recycles a dropped buffer" and "the allocator really calls the kernel"
is not assumed.

## Predictions, with the witness that decides each

P1. **2,500 dropped 18 KB `new_buffer` calls cost >= 0.15 s** - at least 60 us
    each, i.e. most of the 276 ms. Witness: arm A's total.

P2. **`new_buffer_with_data` is not cheaper than `new_buffer`** (it allocates and
    then copies): arm B >= arm A.

P3. **Reuse costs <= 0.03 s for the same 2,500 rounds** - at least 5x less than
    allocation. Witness: arm C.

P4. **The cost is a latency, not a size**: arm A's per-call time at 4,608 B is
    within 2x of its time at 36,864 B. Witness: arm D's three rows.

P5. **Holding the buffers alive is not slower than dropping them** by more than
    2x, because a drop only returns the block to Metal's own pool. Witness: arm
    A's two variants.

## Falsifiers

- F1: arm A totals <= 0.05 s (<= 20 us per call). Then buffer creation is not
  the 276 ms, the hypothesis dies, and the host side must be found with phase
  timers inside the engine rather than inferred from allocation counts.
- F2: arm C is slower than arm A. Then reuse is not the fix and the round
  reports that the engine's churn is already cheap.
- F3: arm A grows faster than linearly with the number of buffers (i.e. holding
  them alive is 10x worse). Then the engine's live set, not its call count, is
  the quantity to fix.

## What this round can and cannot decide

It can price the one term that is 24% of the step and has never been attributed.
It cannot move the KPI: no engine code changes, and the KPI carries at 0.881.

If P1 holds, round 60 is an allocator cache keyed by size (arm C's pattern) and
its predicted gain is 0.15-0.25 s a token, i.e. 1,135 -> 0.89-0.99 s and
0.881 -> 1.01-1.12 tok/s. That is a code change of a few dozen call sites, and
it is only worth making if the call really costs 110 us.

## Addendum, written at 03:52Z before arm E was run

Arms A-D are in: 4,608-36,864 B `new_buffer` costs **4.2-7.7 us**, so 2,500 of
them is **0.011-0.021 s**, not 0.276. F1 has already fired against the
allocation hypothesis, so the round adds the obvious next suspect in the same
binary and the same session, with its prediction stated before it runs.

The decode loop does not only create buffers; it creates **1,235 command buffers
and compute encoders a token**, with ~40 Objective-C calls each to set six
buffers, four scalars and one dispatch. That is object churn the site stats
cannot see, because the site timers start at `commit()`.

P6. **The full per-commit round trip on a do-nothing kernel costs 0.15-0.30 ms**,
    i.e. 1,235 commits a token is 0.19-0.37 s - the whole 276 ms host gap, and it
    is object churn rather than GPU work. Witness: arm E's per-commit time at
    1,235 commits, against the same kernel timed as one command buffer holding
    1,235 dispatches.

P7. **Of that round trip, >= 60% is outside the GPU wait** - the encoder
    creation, the six `set_buffer` calls, the `end_encoding` and the commit.
    Witness: arm E's commit-only variant against its commit-and-wait variant.

F4. If arm E's per-commit time is <= 0.05 ms, then command-buffer churn is not
    the 276 ms either, and the host side has to be attributed inside the engine
    with phase timers rather than inferred from call counts.
