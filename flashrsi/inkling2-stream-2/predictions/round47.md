# Round 47 - the 6-8x is in the binding, and page alignment is the suspect

Written 2026-12-14, before the code change and before the bench.

Numbered 47: a parallel session in this worktree wrote round 46 (an eight-way
row split for the dense q6 / q8 / router matvecs) at 17:45 and its reader is
running. Nothing here touches the engine, the shared MSL library or the device
while that reader is live.

## What round 45 left open

Round 45 measured the shipping expert matvecs off the model, at the real shapes,
on resident buffers: **36.12-37.01 GB/s**, 2.084 ms for the eight gate_up plus
eight down dispatches of one layer-token. Round 44 measured the same work inside
the engine at **12.446-17.167 ms** per `expert_encoder` command buffer,
4.45-6.13 GB/s. The kernel is **5.97-8.24x faster than the engine runs it**, and
round 45's own falsifier F1 fired on that.

Round 45 also closed the obvious kernel-side explanation: threadgroup-resident
dequantisation tables are 1.04-1.10x, not 3x, and the device address space is
*worse* (-25% on the down shape). So the gap is between the kernel and the
command buffer.

## The mechanism this round names

Round 45's bench bound `w` as a resident `StorageModeShared` buffer. The engine
binds each pinned expert slice with
`new_buffer_with_bytes_no_copy(ptr, len, StorageModeShared, None)` directly over
the model mmap. Metal's contract for that call is that **the pointer is
page-aligned and the length a multiple of the page size**. The slices are
neither:

| slice | bytes | mod 4,096 | mod 16,384 | page-aligned slices |
|---|---:|---:|---:|---|
| `ffn_gate_up_exps` per expert | 5,474,304 | 2,048 | 2,048 | 1 in 8 (16 KB pages) |
| `ffn_down_exps` per expert | 4,064,256 | 1,024 | 1,024 | 1 in 16 (16 KB pages) |

Apple silicon reports a 16 KB page, so **seven of every eight gate_up slices and
fifteen of every sixteen down slices are bound at an address Metal's contract
forbids**, and the engine neither crashes nor returns nil - so Metal is doing
*something* with them. The candidates are a driver-side realignment copy, a
per-buffer VM mapping that the aligned path avoids, or a loss of whatever
fast path an aligned no-copy buffer gets.

The magnitude fits. The gap is 10.4-15.1 ms per layer-token for 76.31 MB; a
realignment copy of 76.31 MB at a typical 6-8 GB/s is 9.5-12.7 ms.

Why no earlier round could have seen it: round 33 chose `nocopy` over `copy` on
the decode path and measured the *host* term (5.04 -> 0.25 s/token), which a
driver-side cost inside `commit`/`wait` does not appear in; round 42 changed the
thread count; round 43 changed only which policy the *prefill* used; round 45
bound an aligned buffer and never varied the alignment.

## The change

Three further arms in `expert_matvec_bench`, no engine change, no shared file
touched:

- **R1** resident `StorageModeShared` - round 45's arm A, the 37 GB/s baseline.
- **R2** `new_buffer_with_bytes_no_copy` over an mmap of a scratch file, at a
  **page-aligned** offset, every page pre-touched by the host first.
- **R3** the same mmap and the same pre-touch, bound at the engine's own
  residue: **offset + 2,048 B**, i.e. not page-aligned.
- **R4** `new_buffer_with_bytes_no_copy` over a `posix_memalign`ed anonymous
  allocation, to separate "no-copy" from "file mapping".

Each mmap arm reports its own `mincore` residency before it is timed, so an arm
is labelled by the residency it actually had rather than by the residency it was
meant to have. The scratch file lives in the session scratchpad, is written by
this binary, and is deleted after.

## Predictions, with the witness that decides each

P1. **No-copy over a resident, aligned mapping is free**: R2 is within 15% of
    R1 (31.5-42.5 GB/s on the gate_up shape).

P2. **Alignment is the mechanism**: R3 is **at least 2x slower than R2**, and
    the ratio R2/R3 is between 2x and 8x - the lower end leaves part of the
    engine's 6-8x unexplained, the upper end accounts for all of it.

P3. **Numerics are unchanged**: every arm is bit-exact against R1 over the same
    36,864 rows (relative max 0.0, cosine 1.0), and each arm is stable over 4
    further repetitions.

P4. **The arms differ in binding, not residency**: `mincore` reports >= 95%
    resident for R2, R3 and R4 before timing, and R4 is within 15% of R2 (the
    file mapping is not itself the cost).

## Falsifiers

- **F1**: R2 differs from R1 by more than 15%. Then no-copy binding itself costs,
  independently of alignment, and the next question is what Metal does with ANY
  externally-owned pointer rather than with a misaligned one.
- **F2**: R3 is within 20% of R2. Alignment is free, and the only candidate left
  standing for the engine's 6-8x is page RESIDENCY - rounds 43 and 44 sampled
  15.7-21.3% - which is a memory-pressure question, not a kernel or binding one,
  and belongs to a round that measures residency rather than tunes a dispatch.
- **F3**: any arm disagrees numerically, or with itself across repetitions. That
  arm is void and is reported void.
- **F4**: Metal refuses the misaligned no-copy buffer - returns nil, raises, or
  produces garbage. Then the engine cannot be doing what `bind_slice` reads as
  doing, and the first thing to fix is this round's reading of it, not the
  engine.

## Standing caveat from round 45

Four of that round's eight arm measurements sat within 3% of each other, about
the bench's own repeat spread at five repetitions. **Nothing this bench reports
under about 5% is believed without a second setting**, so P1 and P4's 15% bands
are deliberately wider than the effect they would have to exclude, and P2 asks
for 2x rather than for a few per cent.

## What this round does not claim

It does not move the KPI: no reader runs and the engine is unchanged. The KPI
carries at round 43's 0.491 until round 46's reader lands.
