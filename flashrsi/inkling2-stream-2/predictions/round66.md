# Round 66 - collapse a layer's light-kernel round trips, with the primitives round 62 already proved

Written 2026-12-15 before any code change, under the measurement rule set in
`ab57ffc`: the KPI resolves 41% at 2 sigma and decides nothing here; the
per-kernel table decides, and buffer COUNTS are exact.

## The cause

`feed()` issues **979 command buffers a token**, and 482 of them (49%) carry
kernels whose entire cost is the round trip - round 63 measured `sigmoid_mul` at
0.193 ms against round 53's offline empty command buffer at 0.1881 ms, agreeing
to 2.6%. The obstacle is not dependency: round 53 measured
`t(n) = 0.2250 + 0.00339n` for n dispatches in ONE buffer, so a dispatch costs
1/55 of a buffer, and `new_compute_command_encoder()` is the serial type, which
orders dispatches with implicit barriers. The obstacle is that `run_groups`
(`inkling2_session.rs:919`) makes, commits and waits on one buffer per call, and
`norm` (1344), `mix` (1365) and `conv_step` (1411) each take a host `&[f32]`,
upload, dispatch and `read` back.

## Why no new mechanism is needed

Three primitives already exist and have shipped:

| primitive | shape | existing user |
|---|---|---|
| `run_batch` (1065) | N independent dispatches, one buffer | `norm3`, `project4` |
| `run_chained` (1216) | 2 dependent dispatches, one buffer, explicit `memory_barrier_with_resources` | `attn_decode_merge` |
| `encode_into` (963) | one dispatch into a caller's encoder | both of the above |

Round 62 used them only for INDEPENDENT work and its comments say so ("nothing
orders them"), but `run_chained` proves dependent dispatches are already handled.
What is missing is buffer-valued helpers, so a chain longer than two can be built
without returning to the host.

## The change

Add `&Buffer -> Buffer` variants of `norm`, `mix` and `conv_step` that encode
into a caller-supplied encoder, and use them in `feed()` for the three places a
layer's light kernels are adjacent:

| per layer, today | after |
|---|---|
| `mix` 2315 + `norm` 2341, two buffers, host trip between | one chained buffer |
| `mix` 2427 + `norm` 2428, two buffers, host trip between | one chained buffer |
| `conv_step` k 2357 + `conv_step` v 2358, two buffers, independent | one batched buffer |
| `conv_step` attn_post 2413 | unchanged |
| `conv_step` ffn_post 2682 | unchanged |
| **8 buffers** | **5 buffers** |

48 layers x 3 removed = **144 command buffers a token removed, 979 -> 835**.

## Predictions, decided by counts and per-kernel rows

P1. **The stat line reads 835 command buffers a token, not 979** (and 2,340
    kernels unchanged - nothing is removed, only regrouped). This is an exact
    integer, not a timing, so it needs no noise model. Witness: the
    `N cmd buffers, M kernels` clause.
    - If the count lands between 835 and 979, the chaining silently fell back
      somewhere and the round is a partial implementation, not a result.

P2. **The `rms` row falls from 98 buffers to 50 and `mix_apply` from 96 to 48**,
    because each chained pair is attributed to its first kernel, exactly as
    `run_chained`'s own comment records for `attn_decode_merge`. The `conv_taps`
    row falls from 176 to 128. Witness: the per-kernel table's buffer counts.

P3. **The summed wait over the affected rows falls by 144 x 128 x 0.219 ms =
    4.0 s of the 86-110 s decode total**, using round 62's own measured
    0.219 ms a removed buffer. Expressed per token that is **31.5 ms of a
    ~1,040 ms token, 3.0%**.
    - This is BELOW the per-kernel table's own 7% agreement, so P3 is judged on
      the SUM over the three named rows, where the count change is exact and the
      per-buffer rate is the quantity being tested, not on the step.

P4. **KPI: no prediction. NOT LOAD BEARING.** A 3.0% effect cannot be seen by an
    instrument whose pooled relative sd is 20.3% and which resolves 41% at 2
    sigma (`ab57ffc`). The KPI will be recorded with its n and spread and will
    not decide anything.

## Falsifiers

- F1: **the batch self-test fails.** A new self-test in round 62's style must run
  each new chained form twice - as separate command buffers and as one - and
  panic above 1e-6, because sharing an encoder across a barrier is the one new
  thing being asked of the GPU. If it fires, the round is void, not a result.
- F2: **the removed buffers do not reduce the summed wait of the three rows by at
  least 2.0 s** (half of P3's figure). Then round 62's 0.219 ms a buffer does not
  generalise beyond the three groups it batched, and the 183 ms a token sizing in
  `169f440` is wrong at its root - which would retire the largest un-refuted
  lever this campaign has.
- F3: **any kernel row's per-buffer ms rises above its round 65 value by more
  than 7%** on the rows NOT touched, i.e. the machine-state control moves. Then
  the comparison is not clean and the round must be repeated, not interpreted.

## What this round deliberately does not attempt

The full collapse to ~96 buffers a token, worth 183 ms, needs every intermediate
to stay on the GPU through the whole layer, including across the router's top-k
readback. This round changes three adjacent pairs and leaves the other 835
buffers alone, so that if the self-test or F2 fires, what failed is small and
named.
