# Round 46 - eight-way row split for the dense matvecs (q6 / q8 / router)

Written 2026-12-14, before the code change and before the reader.

Numbered 46, not 45: a parallel session in this worktree recorded a round 45
(a model-free expert-matvec bench) while this prediction was being written and
built. Nothing below was changed after its measurement; the reader was already
running against the binary built from this change.

Note on the record: the reader's per-dispatch table is the round's witness for
P1/P2; the 16-token A/B frame is its session-level correctness witness, because
the probe exercises the shared MSL library but not the session's dispatch
choice.

Round 44's decode-scoped table named three dense rows and their geometry:

| row | buffers/token | ms/buffer | s/token (run 2 / run 3) |
|---|---:|---:|---:|
| q6_matvec | 121 | 2.806 / 2.560 | 0.343 / 0.310 |
| q8_matvec | 168 | 0.960 / 0.883 | 0.154 / 0.141 |
| router_matvec_f32 | 112 | 1.707 / 1.726 | 0.191 / 0.191 |

Together 0.65-0.69 s of the 1.59-1.85 s warm token. Both kernels launch **one
thread per row and 256-thread groups**, so a q projection of 6,144 rows is 24
threadgroups doing a serial 18-block loop each, and the f32 router is 384 rows =
**2 threadgroups**. q6 moves ~23 MB per dispatch in 2.6 ms (8.9 GB/s) while q8
moves a similar payload at 33 GB/s - same shapes, same residency, 3.7x apart,
which is a thread-occupancy difference rather than a memory-system one.

Round 42 already established the fix on the expert matvecs: `gid` decodes to
(row, segment), the block loop is strided by 8, and the eight lanes fold with
`simd_shuffle_down(1,2,4)`. It held correctness at rel 2.467e-6.

## The change

- `dense_matvec_q6k_x8`, `dense_matvec_q8_0_x8`, `router_matvec_f32_x8`: the same
  arithmetic and the same per-block order, with eight rows' lanes per row and a
  1/2/4 shuffle fold; lane 0 writes the row.
- `project` and `densify` dispatch `rows * 8` threads instead of `rows`.
- `INKLING_DENSE_SPLIT=0` keeps the old one-thread-per-row path as the A/B.

## Predictions, with the witness that decides each

P1. **q6 per dispatch falls to 0.6-1.1 ms** (0.08-0.13 s/token), **q8 to
    0.35-0.60 ms** (0.06-0.10 s/token), **router to 0.45-0.75 ms** (0.05-0.08
    s/token). Witness: the decode table's `q6_matvec_x8` / `q8_matvec_x8` /
    `router_matvec_f32_x8` rows.

P2. **The dense family is 0.20-0.33 s/token** (from 0.65-0.69). Witness: the
    three rows' s/token in the same table.

P3. **The warm step is 1.42-1.62 s and the median KPI 0.62-0.70 tok/s**
    (against 0.471 this round and 0.491 last). Witness: the reader's three steps
    and median.

P4. **Correctness is unchanged inside the campaign's band**: twelve probe
    positions at rel <= 5e-5 (expect 2.4-3.5e-6 after the reassociation), cosine
    >= 0.999999, equal argmax, the 1,150-row window at <= 5e-5, and the same four
    frame tokens. Witness: the probe and the frame.

## Falsifiers

- F1: a q6 dispatch stays >= 1.6 ms - the split does not relieve the starvation,
  and the row is bound by something the thread count does not move.
- F2: the dense family stays >= 0.45 s/token.
- F3: a warm step >= 1.75 s, or a median KPI <= 0.55 tok/s.
- F4: probe rel > 5e-5, cosine < 0.999999, a different argmax, or a different
  frame.

## What this does not claim

Not 6.49, and not a step to it by itself: even a zero-cost dense family leaves
~1.2 s/token, and 6.49 needs 154 ms/token against 1,236 command-buffer round
trips whose cheapest observed cost is 0.319 ms (scale_clip_rows), i.e. 0.39 s of
pure dispatch floor per token. What this round buys is the split between
"thread-starved matvec" and "the floor is elsewhere", and it is the same edit
that took the expert path's cold term down 27% in round 42.
