# Round 45 - measure the expert matvec off the model, and test the constant-space hypothesis

Written 2026-12-14, before any code change and before the bench.

## What round 44 settled

The decode-scoped per-kernel table (`INKLING_SITE_STATS=decode`, commit e3b3956)
puts the warm token in two places:

| row | run 2 s/token | run 3 s/token | share |
|---|---:|---:|---:|
| `expert_encoder` | 0.82 | 0.60 | 37.7-44.7% |
| `q6_matvec` | 0.34 | 0.31 | 18.4-19.6% |
| `router_matvec_f32` | 0.19 | 0.19 | 10.4-12.2% |
| `q8_matvec` | 0.16 | 0.15 | 8.7-9.4% |
| `attn_decode` | 0.07 | - | 3.8% |
| total | 1.845 | 1.585 | |

Round 35 is closed against that table: the whole decode attention is 70 ms per
token, below the KPI estimator's own 123-125 ms run-to-run gap. The expert
encoder is 8.6-11.7x larger and is the campaign's remaining term.

## The rate, from the bytes

Per expert per layer, read from the kernels and the tensor shapes:

- `ffn_gate_up_exps`: 4,608 rows (2 x dexp, dexp = 2,304) x 4,608 elements,
  IQ2_XXS at 66 B per 256 -> 18 blocks x 66 = 1,188 B/row = **5,474,304 B**
- `ffn_down_exps`: 4,608 rows (d) x 2,304 elements, IQ3_XXS at 98 B per 256
  -> 9 blocks x 98 = 882 B/row = **4,064,256 B**
- per expert **9,538,560 B = 9.54 MB**, which is the figure measured at blk.0
- x 8 selected experts = **76.31 MB per layer-token**
- x 48 layers = **3.663 GB per token**

Against round 44's measured 12.446-17.167 ms per `expert_encoder` command
buffer, that is **4.45-6.13 GB/s**. On a host whose DRAM reaches about
800 GB/s, the expert matvec runs at **0.56-0.77% of peak**. Expressed as
weights, 14.21 Gweight per token at 0.60-0.82 s is 17.3-23.7 Gweight/s.

Two rounds have already failed to move this. Round 42 gave the kernel eight
threads per row instead of one - the cold step fell 27% and the warm step did
not move. Round 43 bound the prefill's slices no-copy - the prefill host term
fell 83% and the warm step did not move. Neither thread count nor binding is
the limit, and the campaign has never measured this kernel anywhere except
behind a 25-minute prefill.

## The mechanism this round names

Both split kernels take their dequantisation tables and the activation vector
in the **`constant` address space**:

```
kernel void expert_matvec_iq2xxs_s8(device const uchar* w  [[buffer(0)]],
                                    constant float* x      [[buffer(1)]],
                                    constant ulong* grid   [[buffer(2)]],
                                    constant uchar* ksigns [[buffer(3)]], ...
```

and index all three **non-uniformly**:

- `grid[idx]`, `idx = (aux_g >> 8k) & 255` - data-dependent, 256 entries
  (2 KB as `ulong`, 1 KB as `uint` in the IQ3_XXS arm);
- `ksigns[(aux_s >> 7k) & 127]` - data-dependent, 128 B;
- `x[vbase + ii]`, where `vbase` derives from `b = seg + 8n` and `seg = gid % 8`,
  so a 32-lane simdgroup holds **eight** distinct `vbase` values.

The `constant` address space on Apple GPUs is served by a broadcast path built
for values that are uniform across a simdgroup. A divergent index is replayed
per distinct value, so one `grid` lookup can cost up to 32 serialised fetches
instead of one cached load. The inner loop performs **32 such lookups per
256-weight block** (8 `ib32` x 4 `k`), each followed by eight `x` reads from
the same space.

That is the only candidate so far whose magnitude matches the deficit. It is
also invisible to both earlier rounds: more threads replay more, and a
different binding of `w` does not touch `grid`, `ksigns` or `x` at all.

## The change

A **model-free offline bench**, `crates/ds4_metal/src/bin/expert_matvec_bench.rs`,
on the pattern of round 35's `attn_split_check`:

- builds the library from `MATVEC_MSL`, fills a `w` buffer of the real size
  (5,474,304 B for the IQ2_XXS arm, 4,064,256 B for IQ3_XXS) from a seeded LCG,
  and keeps it resident in a private buffer so no page fault and no model read
  enters the timing;
- times the REAL kernels at the REAL shapes, one encoder, N repetitions,
  reporting ms per dispatch, GB/s and Gweight/s;
- arms, all numerically compared against arm A:
  - **A** the kernel as it ships (tables and `x` in `constant`);
  - **B** `grid` and `ksigns` copied into `threadgroup` memory at kernel entry
    (2 KB + 128 B against a core's 32 KB) with one barrier, `x` unchanged;
  - **C** `grid`, `ksigns` and `x` all moved to the `device` space;
  - **D** B plus `x` in `device`.

The engine is **not changed by this round**. The bench is the deliverable; a
later round applies whichever arm wins, with its own prediction.

## Predictions, with the witness that decides each

P1. **Arm A reproduces the engine**: the standalone kernel reaches 3.5-8.0 GB/s
    on the gate_up shape, i.e. within 1.8x of the engine's measured
    4.45-6.13 GB/s. The loss is in the kernel, not in the command buffer, the
    binding or the residency.

P2. **The constant space is the limit**: arm B is at least **3x** arm A on the
    gate_up shape, and arm D is at least as fast as arm B.

P3. **Numerics are unchanged**: every arm agrees with arm A at relative max
    <= 1e-6 and cosine >= 0.999999 over 4,608 output rows, each arm run 5 times
    with no run-to-run disagreement (the barrier class round 35 found needs the
    repetition, not just the comparison).

P4. **It is cheap**: the whole sweep completes in under 120 s of wall time and
    under 20 s of GPU time, so it can run between another session's rounds
    rather than against them.

## Falsifiers

- **F1**: arm A is 2x or more FASTER than the engine's 4.45-6.13 GB/s. Then the
  kernel is not the loss and the next round belongs on the command buffer -
  24 serialised dispatches per layer-token, the 8 host readbacks of 4,608 floats
  and the CPU accumulation that follow each wait.
- **F2**: arm B is within 20% of arm A. The constant-space hypothesis is
  refuted; the remaining candidates are the scalar dequant loop itself
  (about 6 ALU operations per weight for one FMA) and plain memory latency.
- **F3**: any arm disagrees numerically, or disagrees with itself across its 5
  repetitions. That arm is void and is reported as void, not as a result.
- **F4**: the bench cannot be built or the kernels refuse the synthetic shapes.
  Then nothing is claimed and the round records the refusal.

## What this round does not claim

- It does not move the KPI. No reader runs, the engine is unchanged, and the
  KPI carries at round 43's 0.491 (round 44's 0.471 is `inconclusive`, measured
  through a 25.1 GB swap exhaustion).
- It does not revisit the estimator. The run2-to-run3 gap of 123-125 ms stands
  as the resolution any later engine round has to clear.
