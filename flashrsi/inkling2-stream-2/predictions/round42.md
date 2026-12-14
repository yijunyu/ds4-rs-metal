# Round 42 - give the expert matvec more than one thread per row

Written 2026-12-14, before the kernels are changed and before the reader.

Round 41 priced the warm decode wait and found the expert encoder at **149.4 s of
request 2's 217.6 s** (>= 55%), 24.1 ms per layer-buffer, with 48 of those
buffers per token. It also found why: `expert_matvec_iq2xxs` gives **one thread
one output row** and streams the whole row serially - 18 blocks of 66 bytes for
the 4,608-row gate_up at d = 4,608 - so a layer's gate_up dispatch is
`(4608 + 255) / 256 = 18` threadgroups of 256 threads, 4,608 threads in total on
a 64-core GPU. The measured effective throughput is 3.3 GB/s (3.85 GB of drawn
expert bytes per token over ~1.15 s), two orders of magnitude below DRAM, and
the same signature appears in the micro-benchmark: the probe's three-dispatch
`--metal-ffn` path takes 5 ms for one expert's 9.5 MB of weights.

This is a thread-starvation shape, not a bandwidth or ALU limit, and it is the
cheapest hypothesis in the campaign to test: the weights are already resident,
the math does not change, and only the mapping of threads to work does.

## The change

Two new kernels, one per quantised type the subject model's experts use:

- `expert_matvec_iq2xxs_s8` - gate_up, IQ2_XXS, 4,608 rows x 18 blocks
- `expert_matvec_iq3xxs_s8` - down, IQ3_XXS, 4,608 rows x 9 blocks

`gid` decodes to `row = gid / 8`, `seg = gid % 8`; the block loop is strided
(`for b = seg; b < blocks_per_row; b += 8`), and the eight lanes of a row are
summed with a `simd_shuffle_down` tree (deltas 1, 2, 4, aligned inside each
32-lane simdgroup), lane 0 writing the row. The dispatch becomes `rows * 8`
threads - 144 threadgroups for gate_up, 144 for down, 12,288 rows per layer in
flight instead of 4,608 threads.

Only the **decode** path switches (`pso.mv2` -> `mv2x8`, `pso.mv3` -> `mv3x8`).
Prefill keeps its token-batched kernels unchanged, so the A/B is decode-only and
the prefill's 1,990 s wall time is not in the comparison.

The frozen reader follows unchanged (1,135-token prompt, 128 greedy tokens, three
runs, one process, `INKLING_EXPERT_CACHE=0`, `INKLING_EXPERT_PIN_GB=80`).

## Predictions, with the witness that decides each

P1. **The split pays 2-4x**: the expert layer-buffer falls from 24.1 ms to
     6-12 ms, and the expert decode term from 149.4 s to 40-75 s per run.

P2. **The warm step moves by 0.25-0.55 s**: run 2 steps 1.35-1.65 s against
     round 40's 1,902.02 ms, run 3 1.25-1.55 s, and the **median is 1.35-1.65 s
     = 0.59-0.71 tok/s**.

P3. **Nothing else moves**: dense rows stay within +-20% of round 41's per-buffer
     costs, hits/misses/reads stay at 49,152 / 0 / 0 in the warm runs, pinned
     stays 69.0 GB and host <= 0.3 s/token.

P4. **The split kernel is numerically equivalent**: the probe's twelve positions
     keep rel <= 5e-5, cosine >= 0.999999 and argmax equality, the 1,150-row
     window stays inside 5e-6, and the frame emits the same four tokens.

## Falsifiers

- F1: the expert buffer falls below 4 ms (>= 6x) - a jump that large would mean
  the wait was hiding something other than thread starvation; check the
  correctness gate and the wait accounting before believing it.
- F2: the expert buffer stays >= 20 ms (< 1.2x) - the row-streaming thread is not
  the limit, and the expert term is arithmetic-bound after all.
- F3: run 2's step >= 1.85 s - no movement, whatever the buffer row says.
- F4: the probe's rel > 5e-5, cosine < 0.999999, an argmax difference, or a
  different frame - the reduction is wrong and the round is void.
- F5: reader exit 3, or a request over 3,600 s.

## What this round does not claim

Not the target. If P2 lands, the KPI is ~0.6-0.7 and the same starvation
diagnosis applies to the **dense** matvecs (q6_matvec is 22.5% of the table at
2.0 ms per buffer with 6,144-row projection dispatches = 24 threadgroups), which
is round 43's A/B; the prefill's 139 GB of per-request copies remain the largest
term in the served wall clock and still do not enter the KPI.
