# Round 51 - the engine allocates a buffer per dispatch, and the GPU pays for the pages

Written 2026-12-14, before the code change and before the reader.

Numbered 51: a parallel session holds 49 (tier residency, written, not yet
measured) and 50 (the SLC sweep, recorded as F1 firing - the bench's 37 GB/s is
a streaming rate, flat from 5.5 MB to 1,401 MB with a 6.3% spread).

## What round 50 settled, and what it leaves open

The bench is not measuring a cache. The same kernel at the same shapes moves
**35.89-38.30 GB/s** at every working set it can allocate, and the engine moves
the same work at **4.67-6.44 GB/s** out of the pin tier and **0.11 GB/s** out of
a fresh no-copy mapping. So the 5.8-8.0x is real and it is inside the engine.

The replan's correction makes the second half of the puzzle sharper: the six
attention projections (3.509 GB/token, 38% of the traffic) are bound **once** at
session open into resident anonymous buffers, never re-bound, never evicted,
and they run at **9.2-11.4 GB/s** against the same bench's 37.6. Placement
cannot explain a gap that is the same size on weights where placement is not a
variable. Something in how the engine *executes* a dispatch is 3-8x.

## The mechanism this round names

The bench hands the GPU buffers it allocated once and wrote repeatedly. The
engine calls `new_f32` **1,152 times per token** for the expert half alone (3
buffers x 8 experts x 48 layers) and once or twice per dense dispatch, and every
one of those is a fresh `MTLBuffer` whose pages have never been written. The GPU
writes into them inside the command buffer, so the zero-fill and the page
faults land on the GPU's timeline - which is exactly where the table measures.
`INKLING_SITE_STATS` times `commit()` to `wait_until_completed()`, so host work
before the commit is excluded and a fresh page written by a kernel is not.

That also explains the uniformity: `mix_apply` at 0.268 ms per buffer and
`conv_taps` at 0.286 are the same ~0.27 ms whether the kernel does 4 MB or 40 KB
of arithmetic, and q6 at 2.56 ms for 23 MB is 0.27 ms of that floor plus 10 GB/s
of transfer. Every row is paying a per-dispatch constant that the bench's
reused buffers do not pay.

## The change

- `new_f32` hands back a buffer from a per-size pool instead of allocating. The
  cursor is rewound at the top of every layer, so a layer's buffers are the same
  objects as the previous layer's, and after the first layer the GPU writes to
  pages it has touched before. Memory stays bounded by the peak in-flight count
  per size.
- `INKLING_SCRATCH_POOL=0` keeps the old allocation as the A/B.
- **Instrument, and it cannot touch the KPI**: the layer-major prefill asks the
  pin tier for `(layer, expert)` before `raw_expert` + `bind_slice`. The previous
  request's decode materialised 69.0 GB over 7,234 pairs and the next request's
  prefill wants almost exactly that set, but re-reads 132.1 GB from the volume
  because nothing ever asked. At this volume's 33 MB/s that is 67 minutes per
  request. Binding a tier entry cannot change `step(engine)`; it changes what the
  instrument costs.

## Predictions, with the witness that decides each

P1. **The expert row falls from 12.446-17.167 to 2.0-6.0 ms per command buffer**
    (0.10-0.29 s/token). Witness: the decode table's `expert encoder` row.

P2. **The dense rows fall with it**: `q6_matvec_x8` 2.56 -> 0.7-1.4 ms,
    `q8_matvec_x8` 0.88 -> 0.35-0.70, `router_matvec_f32_x8` 1.71 -> 0.35-0.70,
    and `q6_matvec` (the LM head, 786 groups in one buffer) 0.33 s/token ->
    0.10-0.18. Witness: those four rows.

P3. **The warm step falls to 1.10-1.50 s and the median KPI to 0.67-0.91
    tok/s** (n=3, with the span reported). Witness: the reader's three steps.

P4. **The protocol completes**: requests 2-4 bind 55-90 GB from the tier (5,800
    to 9,400 slices) and prefill in 25-40 minutes against request 1's 60-75.
    Witness: the four prefill lines' `from the pin tier` field.

P5. **Correctness is unchanged**: rel <= 5e-5, cosine >= 0.999999, equal argmax,
    the 16-token frame identical between `INKLING_SCRATCH_POOL=1` and `=0`.

## Falsifiers

- F1: the expert row stays at >= 10 ms per command buffer. Then a fresh page is
  not what the GPU pays for, and the per-dispatch constant has another source.
- F2: the warm step stays at >= 1.75 s or the median KPI at <= 0.55.
- F3: the reader exits non-zero, or the protocol does not finish inside the
  lease, or a prefill exceeds 7,200 s.
- F4: a different frame, a probe position past rel 5e-5, or the two
  `INKLING_SCRATCH_POOL` arms disagreeing.

## Against the replan's ceilings

This round does not touch either structural ceiling: 9.167 GB/token at 37.6
GB/s is 4.10 tok/s with free dispatch, and 1,236 command buffers at 0.30 ms is
2.70 tok/s with free kernels. It attacks the third gap - the engine running its
own kernels 3-8x below what they do outside it - because that gap multiplies
both ceilings and it is the only one nobody has priced.
