# Round 62 prediction — the control was measured on a build with every ARM fast path compiled out

## The finding this round tests

`-mcpu=native` under **gcc 10.3.1** on this host resolves to **`-march=armv8-a -mcpu=generic`**.
Verified by asking the compiler, not by reading the configure log:

| macro | build | CPU actually has (lscpu) |
|---|---|---|
| `__ARM_FEATURE_DOTPROD` | **OFF** | `asimddp` |
| `__ARM_FEATURE_MATMUL_INT8` | **OFF** | `i8mm`, `svei8mm` |
| `__ARM_FEATURE_FP16_VECTOR_ARITHMETIC` | **OFF** | `asimdhp` |
| `__ARM_FEATURE_SVE` | **OFF** | `sve`, `svebf16`, `svef32mm` |
| `__ARM_FEATURE_BF16_VECTOR_ARITHMETIC` | **OFF** | `bf16` |
| `__ARM_NEON` | ON | — |

With `-march=armv8.2-a+dotprod+i8mm+fp16` the first two turn **ON**.

**So round 61's 2.99 tok/s measured a crippled binary.** ggml's ARM quant kernels are guarded
by these macros at compile time, so the fast paths were not merely unused — they were **absent
from the object code**.

This is the day's recurring shape, caught in the instrument rather than in a conclusion:
`GGML_NATIVE=ON` plus a configure line reading *"Adding CPU backend variant ggml-cpu:
-mcpu=native"* presents as "native optimisations enabled" while delivering baseline ARMv8. Same
family as a `--override-kv` that is accepted and silently dropped, and as a warning that repairs
the condition it warns about. **A flag accepted is not a flag honoured.**

## P1 — the A/B on compile flags alone

Build a SECOND binary in a separate directory, differing **only** in `-march`, and run the same
model at the same thread count on the same host.

**Prediction: 1.5x to 4.0x on `tg128`.** Basis: ggml's ARM paths for 4-bit quants lean on
`vdotq_s32` (dotprod) and `vmmlaq_s32` (i8mm); published ARM gains for these kernels are
commonly 2-3x over the NEON baseline, and IQ4_XS shares that dequant machinery.

- **F1a** 1.5-4.0x -> **the flags were the binding constraint**, round 61's `f` of 0.075 was an
  artefact of the build, and the bandwidth framing is rehabilitated.
- **F1b** below 1.1x -> the i-quant kernels do not take these paths; the host really is this
  slow at decode, and F1c of round 61 stands. The target is then **unreachable here too**.
- **F1c** above 4.0x -> larger than the literature; re-check that both arms loaded the same
  file and ran the same number of tokens before believing it.

## P2 — what each outcome means for the KPI

`f_new = f_old x speedup = 0.075 x s`, and
`predicted Small tok/s = f_new x 182.3 / 3.8486 = 3.55 x s`, before the MoE gather discount of
0.6-0.9.

| speedup s | implied Small tok/s | x MoE discount | vs target 6.49 |
|---|---|---|---|
| 1.0 (F1b) | 3.6 | 2.1 - 3.2 | **short** |
| 1.5 | 5.3 | 3.2 - 4.8 | **short** |
| 2.0 | 7.1 | 4.3 - 6.4 | **borderline, still short** |
| 3.0 | 10.7 | 6.4 - 9.6 | **at or over** |
| 4.0 | 14.2 | 8.5 - 12.8 | **over** |

**The target needs a speedup near 3x, not merely a positive one.** So "it got faster" is not the
result to look for; the threshold is written here before the measurement so a 2x cannot later be
read as a success.

## P3 — the thread sweep in flight is NOT void, but its absolute numbers are

A sweep over 1..80 threads is running on the crippled binary. Its **absolute** rates cannot be
used for `f`. Its **shape** — where decode peaks in thread count — is expected to survive the
flag change, because per-layer synchronisation cost is not a function of the quant kernel.

**Prediction: the peak thread count moves by at most one step of the sweep grid.** If the peak
moves a lot, then the flags changed the compute/sync balance and the sweep must be repeated on
the fixed binary rather than reused.

## Honest accounting of a cost I am choosing to pay

Building the second binary while the sweep runs adds CPU contention and perturbs the sweep. I am
choosing it because the sweep's absolute numbers are already void for `f`, and the clean 80-thread
point (2.99 +/- 0.31) was taken before any contention and is the A/B's "before" arm. The
contention is recorded rather than hidden, and the build is limited to `-j16` on a shared host
that also carries other tenants' multi-day jobs.

## Instrument discipline

- the flags are verified by **asking the compiler for its macros**, never by reading a log line;
- both arms must report the same `size` and `params` in `llama-bench`'s own output, so a
  different file cannot masquerade as a speedup;
- both arms pinned to the same socket with the same `-t`;
- the transfer's rate is re-read after, since it shares nothing with the CPU but the record
  should show it was checked rather than assumed.
