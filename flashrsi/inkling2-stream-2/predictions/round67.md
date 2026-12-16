# Round 67 - fix the selftest's own input, then take round 66's measurement

Written 2026-12-16, before any code change. Numbered 67: 66 is recorded
(`43fe35b`), and no prediction file above 66 exists.

## What round 66 found

Round 66's change (one `run_chained` for `mix`'s two dependent kernels) is
committed and built, but its measurement never started: the extended
`batch_selftest` fired at session creation with

```
mix chained vs two command buffers: worst relative 2.020e1
```

and the reader exited rc=3 with zero profile lines. By round 66's own rule the
round is void.

The falsifier fired on the **test**, not on the change. The selftest builds a
query of

```rust
let query = query[..nq * (states.len() + 1)].to_vec();   // 4 floats
```

while `mix_weights` reads `nq * d` floats per query row (`qv = query + tgid*d`,
then `c < d`). `d` is 256 in the selftest, so both arms read 240 floats past a
16-byte `MTLBuffer`. `f32_buf` copies exactly the slice, and the two arms
allocate different buffers, so they read different memory and disagree by 20x.
Production passes `w.attn_query`, whose length is checked to be `nq*d` at
weight load (`inkling2_session.rs:533`), so the kernel contract is right and
the test input is wrong.

The chained form is therefore **still unvalidated**: it has never been
compared on a legal input, and without `INKLING_BATCH_SELFTEST=1` the server
would have served tokens with it.

## The change

1. The selftest slices the query to `nq * d` - the length the kernel reads and
   the length production guarantees.
2. `mix` asserts `query.len() == nq * d` and every state's length is `d`, so
   this class of malformed input cannot reach the GPU again, in the test or in
   a future call site.

No kernel, no call site and no production arithmetic changes. The round 66
chained form stays as committed.

## Predictions, decided by counts and per-kernel rows

P1. **The selftest passes on a legal query**: `3 rms norms ... worst relative
    0.000e0` and `mix chained vs two command buffers ... worst relative` at or
    below 1e-6. Witness: the two selftest lines, before the first run.

P2. **The stat line reads 883 command buffers a token**, not 979, with 2,340
    kernels unchanged. Exact integer. Witness: `N cmd buffers, M kernels`.

P3. **`mix_apply` falls to 0 or merges into a 96-buffer `mix_weights` row**
    (`run_chained` charges the wait to `pso_a`), `rms` stays 98 and
    `conv_taps` stays 176. The summed wait of the two mix rows falls by at
    least **1.35 s** over 128 tokens - half of round 66's 2.7 s - against
    round 65's fast-run 9.1 s (5.4 + 3.7). Witness: the per-kernel table.

P4. **KPI: no prediction, NOT LOAD BEARING.** A 2.0% effect cannot be seen by
    an instrument with a 20.3% pooled relative sd that resolves 41% at 2 sigma
    (`ab57ffc`). The KPI is recorded with its n and spread and decides nothing.

## Falsifiers

- F1: **the selftest still fails after the input is fixed.** Then the chained
  form is genuinely wrong, `mix` is reverted to `mix_two_buffers` (kept as the
  production path), and the command-buffer lever is retired at its root.
- F2: **the summed wait of the two mix rows does not fall by 1.35 s.** Round
  62's 0.219 ms a buffer does not generalise beyond the three groups it
  batched, and `169f440`'s 183 ms a token sizing is wrong at its root.
- F3: **`rms` or `conv_taps` per-buffer ms moves more than 7% from round 65.**
  The machine-state control moved, the comparison is not clean, and the round
  is repeated rather than interpreted.

## What this round cannot do

It cannot show the KPI moving: 96 of 979 buffers is 2% of a token, below the
instrument's resolution. It exists to make round 66's claim decidable at all,
and to make the engine safe to serve with the chained form if F1 does not fire.
