# v41-prefill round 35 -- prediction (written before measuring, 2026-12-06)

Inside `4_ffn_moe`, which is 95.9% of everything: how much is the GPU busy?

## What is already bounded, without a round

Two results derived from round 34's own log:

- **I/O is a minority of that stage.** `io busy` was 16.8% of 1176 s = 197.6 s of
  wall with at least one expert read outstanding, against `4_ffn_moe` = 839.77 s.
  Expert reads only happen inside that stage, so **at most 23.5% of it can overlap
  any read in flight; at least 76.5% is read-free.** Round 31's independent
  within-run accounting said ~18%. Two derivations agree at 18-23%.
- **It is not FLOP-bound.** 1018 tokens x top-6 x ~27M params an expert x 43
  layers x 2 is about 14 TFLOP. At 10% of an M1 Ultra's ~20 TFLOPS that is ~7 s.
  The stage measures 840 s: **17 GFLOPS, 0.08% of peak**, 8376 dispatches at ~100
  ms each.

So the bulk of the dominant stage is neither waiting on the disk nor doing
arithmetic. This round asks what it IS doing.

## A caveat on round 34's numbers, and the instrument that answers it

The kprof wall timer ends in `commit_wait_stage`, so its span includes **CPU
encode and commit/queue overhead** as well as GPU execution -- and the profiler's
own waits serialize stages that would otherwise overlap. `commit_wait_gpu_us`'s
doc comment says this outright: *"the per-position-commit_wait wall timers lied"*.
The codebase already knew; I derived the same caveat from the numbers.

That function returns the command buffer's GPU-busy micros
(`GPUEndTime - GPUStartTime`). Wired into all four `kprof_*` stages -- uniformly,
because uniformity is what made the shares comparable in the first place -- it
gives per stage: wall, GPU-busy, and **wall - GPU = the host-side cost.**

Fourth time this campaign that the instrument existed already.

## Prediction

LEVEL round: magnitude and delta both LEVELS.

- metric: GPU-busy as a fraction of `4_ffn_moe`'s wall. magnitude **0.20**, band
  **0.05-0.45**.
- basis: 0.08% of FLOP peak over 840 s cannot be a GPU that is busy; and CPU
  dequantisation is a cost shape this codebase has already met -- the IQ4_XS
  inline matvec removed ~70 ms/step of exactly that on the GLM path -- with the
  harness running `DS4_MXFP4_MM_ID=1`.
- falsifiers, meanings fixed now:
  - **GPU-busy above 0.70**: the stage is genuinely GPU-bound, and then the
    0.08%-of-peak figure means the kernels themselves are deeply inefficient
    rather than the schedule. Per the v8 stop clause that is a different
    campaign, and this one stops.
  - GPU-busy between 0.45 and 0.70: neither story holds cleanly; the next step is
    a per-expert split inside the stage, not a lever.
  - **`1_attn_half` and `2_attn_core` showing a GPU share far above
    `4_ffn_moe`'s**: then the MoE stage is distinguished by host work
    specifically, which is the hypothesis, and the three small stages become its
    control group rather than noise.
  - the four stages' wall sum changing by more than the KPI family's own spread
    versus round 34: the added `commit_wait_gpu_us` calls are not equivalent
    replacements for `commit_wait_stage` and the comparison to round 34 is void.
- not claimed: that host work is reducible, or that it is dequantisation
  specifically. This round splits wall into GPU and host. **Naming what the host
  is doing is the round after**, and I have twice this session named a mechanism
  one round before I could measure it.
