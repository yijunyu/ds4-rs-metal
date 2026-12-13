# Round 35 - the attention kernel is one threadgroup per head with the key dimension serial; split it

Written 2026-12-13, before the edit and before any KPI run. Round 34 (the
context curve) was in flight in a parallel writer when this was written; nothing
below depends on its result, and the basis is taken from measured rounds 32-33
and from the kernel source.

## What the source says

`attn_decode` is dispatched in `inkling2_session.rs` as

```rust
run_groups(&self.pso.attn, setup, n_head /* 48 */, hd /* 128 */)
```

so **48 threadgroups of 128 lanes** on a 64-core M1 Ultra: 16 cores get no work
at all, and each busy core runs a single threadgroup, four SIMD groups, which is
far too little to hide memory latency. Inside the kernel
(`inkling2_msl.rs:954`), both heavy phases walk the whole visible window inside
that one threadgroup:

* **scores** - `for (i = lane; i < n; i += tg)`, so each lane takes n/128 rows
  (8 of them at n = 1024) and for each row runs an inner **serial**
  `for (c = 0; c < hd; ++c)` 128-step dot product. Adjacent lanes are 128 floats
  apart in `kcache`, so the row reads do not coalesce: every lane streams its own
  512 B row.
* **output** - `for (c = lane; c < hd; c += tg)` with an inner
  `for (i = 0; i < n; ++i)`. With tg = hd = 128 each lane owns exactly one output
  channel and walks all n rows serially. This phase does coalesce across lanes,
  but it is just as serial in n.

GQA makes the traffic redundant on top of that: `kvh = h / (n_head / n_kv)` =
`h / 6`, so each of the 8 kv slices is read by 6 query-head threadgroups with no
sharing. Device reads are 48 x 1,024 x 128 x 4 B x 2 = **50.3 MB per layer**,
about **2.4 GB per token**, against 8.4 MB of unique bytes per layer.

Both phases being O(n) serial inside one threadgroup is exactly why the step is
affine in the context length, which is what rounds 32-33 bracket: the same
expert path steps at 1,676 ms on a 10-token prompt and 4,077 ms on the
1,135-token protocol. The context-dependent part is **2,401 ms per token**.

## The round

Split the key dimension (flash-decoding). `INKLING_ATTN_SPLIT=S`:

* dispatch `n_head * S` threadgroups, each over a contiguous chunk of
  `ceil(n/S)` rows, each writing a partial `(m, l, acc[hd])`;
* a second dispatch merges the S partials per head with the standard
  log-sum-exp combine, with the sink logit folded in once at the merge.

Both dispatches go into **one** command buffer with a threadgroup/device barrier
between them, so the per-token command-buffer count must not move. `S=1`
restores round 33's kernel exactly and is the A/B arm. Default S=8: 384
threadgroups, six per core on all 64, and each lane's serial chain 8x shorter.

What this does NOT fix: the score phase stays uncoalesced, because each lane
still reads a whole row. Making the dot product SIMD-cooperative is a separate
lever and is deliberately not in this round, so that the measurement attributes
occupancy and chain length alone.

## Predictions, with the witness that decides each

P1. **Correctness unchanged.** Probe rel <= 5e-5, cosine >= 0.999999, argmax
    equal at all twelve positions; the 1,150-row window comparison at global
    rel <= 5e-6; the 4-token frame returns the identical four tokens. The
    log-sum-exp merge is exact in exact arithmetic; f32 reassociation moves only
    the last bits.

P2. **The context-dependent part of the step falls 3-5x.** Of the 2,401 ms that
    separates the 10-token anchor from the 1,135-token protocol, S=8 should leave
    480-800 ms, so step(1,135) goes from 4,077 ms to **1.9-2.6 s**, i.e.
    **0.38-0.53 tok/s**. Witness: the same two-point witness (10-token and
    1,135-token prompts, 24 greedy tokens) run at S=1 and S=8 in one process.

P3. **The short anchor does not move**: step(10) stays within 10% of 1,676 ms.
    At n = 10 there is nothing to split, so this is the control that says the
    change is context-specific and not a general speedup or a general regression.

P4. **The round trips and the host term are unchanged**: 1,236 +/- 1% command
    buffers per token and host 0.2-0.3 s/token. The split must not buy its win
    with more command buffers or more host work.

## Falsifiers

- F1: step(1,135) >= 3.5 s at S=8 - the attention kernel is not what carries the
  context slope. Next suspects, in order: the per-layer `kc`/`vc` host `concat()`
  plus `f32_buf` upload (2 x n x dkv x 4 B = 8.4 MB per layer, ~402 MB per token),
  then `mix` over the growing block stack.
- F2: probe, window or frame changes - the merge is wrong.
- F3: step(10) regresses by more than 10% - the split's fixed cost is not free at
  short context, and S must become context-dependent.
- F4: command buffers per token move by more than 1% - the second dispatch leaked
  into its own command buffer and the win is being paid for with round trips.
- F5: step(1,135) <= 1.0 s - the band is refuted low; the context term was larger
  than the 2,401 ms bracket, and the bracket needs re-reading.

## What this round does not claim

Not the target: even the top of the band is 12x below 6.49 tok/s. Not a change
to the expert path, the cache, or the bind - those are held at the round 33
defaults (nocopy, 4,096 slots, prefetch on a thread). Not a prefill change: the
prefill has its own 1.34 M dispatches and is out of this KPI. And not a claim
that attention is the last context term - the KV re-upload above is untouched and
is measured only if F1 fires.
