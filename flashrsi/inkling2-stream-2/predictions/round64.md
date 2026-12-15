# Round 64 - restore the tier's capacity check, and price what is left in the expert row

Written 2026-12-15, before the run. Numbered 64: 63 is recorded (`cf2b987`),
and no prediction file above 63 exists.

## What round 63 found

Its premise was impossible: `INKLING_EXPERT_PIN_GB=60` grew a **74.0 GB**
tier. Round 62 folded the tier's capacity check into its eviction loop -

```rust
while tier.prefill_budget > 0 && tier.bytes + need > tier.budget { ...evict... }
```

- so with the prefill off the loop body never runs and **every insert is
  admitted**. Round 62 did not show it because 76.7 GB still fitted an 80 GB
  budget.

The consequences were measured, not inferred: 14 GB of the tier outside
`mlock`, 69% of that swapped on a host with 800 MB of swap free, and a fill
run at 9,295.48 ms whose CB wait was only 218.4 s of a 1,189.82 s token wall -
7.6 s a token of host-side volume reads before any dispatch.

## The change

1. **The budget refuses again.** `while bytes + need > budget { if
   prefill_budget == 0 { return None } ... }`: with eviction off an insert
   that does not fit is refused, which is round 60's semantics; with the
   prefill on the loop still evicts, and it is now LRU.
2. **Config back to the known-good regime**: `INKLING_EXPERT_PIN_GB=80`,
   `INKLING_WIRE_GB=60`, prefill off.

No other behaviour changes. This round claims no speedup; it exists because
every budget experiment from here is invalid while the budget is unenforced.

## The expert row, priced before the measurement

Round 63's best run reads the expert row at 4.264 ms a buffer. The buffer is
80 MB of weights (8 gate_up + 8 down slices) plus **8 `situ_pair` kernels**,
and `expert_matvec_bench` times only the matvec half of that shape:

- 80 MB at the bench's 36 GB/s = **2.2 ms**
- so at most 2.2 ms of the 4.264 ms is the weights, and **~2.0 ms is the eight
  `situ_pair` dispatches** - arithmetic the bench does not include, at ~0.25 ms
  a dispatch for a few thousand elements each.

If that holds, the expert row's headroom is not 98 ms but ~45 ms, and the
memory thread is worth half of what round 63 implied.

## Predictions, with the witness that decides each

P1. **The tier never exceeds 80.0 GB**, and the stat line's
    `N of 80.0 GB pinned` shows a tier at or below the budget on every run.
    Witness: that clause, on all three runs.

P2. **The KPI is 0.96-1.06 - a restore, not a gain.** The median is the slower
    of two warm runs, and this round changes nothing that either run does.
    Witness: the frozen reader's median.

P3. **The warm runs keep the 1.3-1.5x bimodality** round 63 measured
    (752.06 against 1,038.07, uniform across every row), because the machine
    factor is untouched by this round. Witness: the per-kernel table of the
    two warm runs.

P4. **The expert row stays at or above 3.4 ms a buffer** even with residency
    perfect, because ~2.0 ms of it is the `situ_pair` arithmetic rather than
    weights. Witness: the `expert encoder` row.

## Falsifiers

- F1: **the tier exceeds 80.0 GB.** The check is still not enforced and the
  round is void.
- F2: **the expert row falls below 3.0 ms a buffer.** Then the row is
  bandwidth-bound after all, the 2.2 + 2.0 decomposition is wrong, and the
  memory thread reopens at full value.
- F3: **the KPI lands below 0.90.** The restore did not restore, i.e. the host
  is not reproducible at all and the median is a coin toss between regimes.

## What this round cannot do

It cannot make a token faster. It removes a self-inflicted unbounded cache and
it prices the largest row. The two things that would move the median are the
machine's uniform 1.4x factor - 15 MB of free pages and 9.4 GB in the
compressor during the slow warm run, against 702 ms p50 during the fast one -
and the 335 ms of small overhead-bound dispatches (router 48, conv 41,
mix_weights 33, rms 30, mix_apply 22, attn 65), which no commit-count change
has ever moved.
