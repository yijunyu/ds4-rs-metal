# Round 53 - the round-trip constant the campaign has never measured

Written 2026-12-14, before the code change and before the measurement.

Numbered 53. Round 49 (tier residency) is written and unmeasured and needs an
engine change in a file the parallel session is holding; this one needs no
engine file at all.

## Why this constant decides the campaign

The engine issues **1,236 command buffers per token**, each with its own
`commit()` and `wait_until_completed()`. Every ceiling in
`notes/replan-the-denominator-and-the-kpi-set.md` that is not about bytes rests
on one number - the cost of that round trip - and that number has never been
measured. It was **inferred** from the engine's cheapest rows: `mix_apply` at
0.268 ms per buffer and `conv_taps` at 0.286, which do 40 KB of arithmetic, and
the 739 unnamed tail buffers at 0.26 s / 739 = 0.352 ms. From that inference the
replan reads a 2.3-3.0 tok/s ceiling and proposes R52, a layer-batched rewrite
of the whole decode path, as the campaign's largest architectural lever.

Rounds 50 and 52 have just closed the two cheapest alternative explanations for
the engine's per-dispatch constant - cache capacity, and virgin destination
pages at 0.008 ms per dispatch. So the constant is either the round trip or it
is memory, and this round prices the first half for two minutes of device time.

## The change

A `bench_noop` kernel in this session's own `bench_msl.rs` - one thread, one
store - dispatched `n` times per command buffer, timed over the same
commit-and-wait window every other arm uses, for n = 1, 2, 4, 8, 24, 48, 96.
Nothing is read, so no byte rate is involved; the only quantities are the
per-command-buffer cost `a` and the per-dispatch cost `b` in `t(n) = a + b*n`.

n = 24 is the engine's expert command buffer and n = 48 its layer count, so the
fit is read at the two shapes a batching change would actually produce.

## Predictions, with the witness that decides each

P1. **The round trip is the floor.** `t(1)`, the cost of a command buffer that
    does nothing, is **0.15-0.45 ms**, bracketing the 0.268-0.352 ms the
    engine's cheapest rows show. Witness: the printed `t(1)`.

P2. **A dispatch is nearly free next to a command buffer.** `b <= 0.02 ms`, so
    `t(48)` is **under 2x** `t(1)`. Witness: the printed per-dispatch slope.

P3. **The model is linear.** A least-squares fit of `t(n) = a + b*n` over the
    seven points has **R^2 >= 0.95**, and `a` agrees with `t(1)` to within 20%.
    If the cost were per-dispatch rather than per-buffer, `a` would collapse
    toward zero and `b` would carry the time.

P4. **The replan's ceiling is confirmed or corrected by arithmetic, not by
    assertion.** `1000 / (1236 * a)` is reported beside the fit as the implied
    tok/s ceiling of the current dispatch count. At `a` = 0.27-0.35 ms this is
    2.3-3.0 tok/s, which is the figure the replan already carries.

## Falsifiers

- **F1**: `t(1) < 0.05 ms`. The round trip is **not** the floor, the engine's
  0.27 ms constant is neither cache, nor virgin pages, nor queue latency, and
  memory placement is the only candidate left standing - in which case round 49
  is not merely next, it is the whole remaining question.
- **F2**: `t(1) > 0.6 ms`. The round trip alone exceeds what the engine's
  cheapest rows pay, which would mean those rows are **not** each paying a full
  round trip and the per-buffer attribution in round 44's table is wrong. The
  table would then need re-deriving before any ceiling is quoted from it.
- **F3**: R^2 < 0.95, or `b > 0.05 ms`. The cost is not a clean per-buffer
  constant and `1000 / (1236 * a)` is not a legitimate ceiling. Report the
  measured points and no ceiling.
- **F4**: the no-op arm is self-unstable across repetitions, or `t(n)` is
  non-monotonic in n by more than its own spread. The instrument is void.

## What is NOT claimed

No KPI claim; the engine is untouched and the KPI carries at round 43's 0.491.
A measured round-trip constant does not say that batching reaches any particular
tok/s - the bytes ceiling of 4.10 tok/s stands in front of it either way - and
it does not say the engine's 12.4-17.2 ms expert row is round trip, since 24
dispatches at even 0.35 ms is 8.4 ms at most and that row reads 80 MB. It
answers one question: what does an empty command buffer cost on this host, and
is 1,236 of them per token the bound the replan says it is.
