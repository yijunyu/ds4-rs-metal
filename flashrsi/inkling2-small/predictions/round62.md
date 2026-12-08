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

---

# CORRECTION to P2's table, written while the A/B arm is RUNNING and before its result exists

The thread sweep on the crippled build finished and **invalidates P2's baseline**:

| threads | tok/s |
|---|---|
| 1 | 1.23 |
| 4 | 4.40 |
| 8 | 4.52 |
| 16 | 4.70 |
| **24** | **4.76 — PEAK** |
| 32 | 4.62 |
| 48 | 4.39 |
| 64 | 3.92 |
| 80 | 2.84 |

**Decode peaks at 24 threads, not 80.** At 80 it is 40% below peak. I had pinned to 80 because
that is where *memcpy* peaked — **transferring a conclusion from one instrument to another**,
the exact error this campaign keeps catching, and it cost 40% of the baseline.

P3 is therefore **refuted on its own terms**: the prediction was that the peak would move by at
most one grid step *between builds*; but the peak was never at 80 in the first place, so the
quantity P3 compared was mis-sited. The sweep's value is the correction, not the comparison.

## The corrected baseline, and why the threshold moves

- corrected best rate: **4.76 tok/s** at 24 threads
- achieved decode bandwidth: 4.76 x 4.577 GB = **21.8 GB/s**
- implied Small rate before any flag fix: 21.8 / 3.8486 = **5.66 tok/s**

The correction factor is **4.76 / 2.99 = 1.59**, which is **measured, not chosen**. The threshold
scales inversely by exactly that factor, so the "needs ~3x" of P2 becomes **needs ~1.9x** at the
pessimistic end. Stated as a table so nothing can be re-read later:

| ARM-flag speedup s | Small tok/s = 5.66 s | x MoE discount 0.6-0.9 | vs target 6.49 |
|---|---|---|---|
| 1.0 | 5.7 | 3.4 - 5.1 | **short** |
| **1.3** | 7.4 | 4.4 - 6.6 | **optimistic end only** |
| **1.9** | 10.8 | 6.5 - 9.7 | **meets it at both ends** |
| 2.5 | 14.2 | 8.5 - 12.7 | over |
| 3.0 | 17.0 | 10.2 - 15.3 | over |

**New threshold: s >= 1.9 meets the target at both ends of the MoE band; s >= 1.3 meets it only
at the optimistic end; s < 1.3 misses.** This is a LOOSENING of the stated threshold and it is
declared with its cause: the baseline it was anchored to was measured at a thread count I had
wrongly imported from a bandwidth probe. The loosening equals the measured correction factor and
nothing more.

## What the A/B must still show, unchanged

Both arms must report the same `size` (4.26 GiB) and `params` (8.19 B). The headline comparison
is at **t=24**, the corrected peak — not t=80. **t=1 is the cleanest kernel-level arm**, with no
threading confound at all: 1.23 tok/s is the number the flags have to move there.
