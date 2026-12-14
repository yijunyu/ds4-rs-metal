# Round 48 - stop pinning the experts: the tier is slower than the page cache it displaces

Written 2026-12-14, before the reader and before any change to the run.

Numbered 48: a parallel session in this worktree holds round 47 (page alignment
of the no-copy expert binding) and its bench runs on the same device.

Round 46's reader produced no served table twice: the first attempt's server
process vanished at the start of run 1's decode, and the second attempt's
warm-up prefill had not finished after 72 minutes because the first attempt's
264 GB of reads had emptied the page cache. Both failures point at the same
resident object: **69.0 GB of anonymous, non-evictable expert copies**
(`INKLING_EXPERT_PIN_GB=80`) sitting inside a 128 GB machine that is also trying
to hold a 132 GB prefill working set.

## The mechanism

Round 44 measured the same 24 kernels at three residencies inside one campaign:

| where the drawn bytes came from | ms per `expert encoder` command buffer | GB/s |
|---|---:|---:|
| cold volume read | 29.960 | 0.32 |
| **pinned anonymous tier** (runs 2-3, 100% hits) | **12.446-17.167** | 4.45-6.13 |
| **file page cache** (run 1's decode, tier still empty) | **4.650** | ~16.4 |

The pinned path is the *slower* of the two warm paths, by 2.7-3.7x, and it is
the one the campaign has been running. The mechanism is not Metal: 69 GB of
anonymous `StorageModeShared` memory under a 132 GB working set is exactly what
the VM compressor and the swap file take, and the host has been sitting at
24.7-30.7 GB of swap for the whole afternoon. Clean file-backed pages are
dropped and re-read instead of being compressed or swapped, and the same bytes
in the page cache measured 16.4 GB/s.

The tier also causes the instrument failures: it is the 69 GB that cannot be
reclaimed when the page cache needs room, and it is what a killed process
returns 23 GB of.

## The change

No code. The frozen reader stops setting `INKLING_EXPERT_PIN_GB=80`; the
runner's default budget is already `0` (`unwrap_or(0)`), which turns
materialisation off and sends every draw through `bind_slice`'s no-copy binding
over the model mmap - the path run 1's decode already took at 4.65 ms per
command buffer. `INKLING_EXPERT_CACHE=0` stays, so nothing else holds bytes.

This is an A/B against rounds 43-46, which all ran the same reader with the same
protocol and the tier on. The binary also carries round 46's dense split, which
never got a served table; the dense rows in this round's table settle round 46's
P1/P2 directly, and this round's step and KPI are reported as the *combination*.

## Predictions, with the witness that decides each

P1. **The `expert encoder` row falls to 3.5-7.0 ms per command buffer**
    (0.17-0.34 s/token, from 12.446-17.167 and 0.60-0.82), over the same 6,144
    buffers. Witness: each decode table's expert row.

P2. **Round 46's dense rows land in their predicted bands** in the same table:
    `q6_matvec_x8` 0.6-1.1 ms, `q8_matvec_x8` 0.35-0.60,
    `router_matvec_f32_x8` 0.45-0.75. Witness: those three rows.

P3. **The warm step falls to 1.20-1.60 s and the median KPI rises to
    0.62-0.83 tok/s** (from 1.85-2.12 s and 0.471), carrying round 46's
    0.65-0.69 -> 0.20-0.33 s/token dense cut plus the expert cut above.
    Witness: the reader's three steps and median.

P4. **The protocol completes inside the lease.** Requests 2-4 prefill in 8-30
    minutes against request 1's 45-75, because 69 GB of anonymous memory no
    longer competes with the 132 GB union; and the process survives all four
    requests, which is the failure mode rounds 46's two attempts hit. Witness:
    the four prefill walls and the reader's exit code.

P5. **Correctness is unchanged**: the 16-token greedy frame stays
    `...The user gave a classic pangram fragment: "The quick brown ` and the
    probe's twelve positions stay at rel <= 5e-5 with cosine >= 0.999999. The
    round changes no arithmetic, so anything else would be a bug in the
    binding policy, not a numerics effect.

## Falsifiers

- F1: the expert row stays at >= 10 ms per command buffer - the tier was not
  the cost and 4.65 ms/buffer was a page-cache artefact of the prefill that
  preceded it.
- F2: the warm step stays at >= 1.75 s or the median KPI at <= 0.55 - the
  expert cut is real but too small to move the token.
- F3: the reader exits non-zero, or any prefill exceeds 7,200 s, or the
  protocol does not finish inside the lease.
- F4: a different frame, or a probe position past rel 5e-5.
- F5: swap does not fall and the decode is *slower* than 12.4 ms/buffer - then
  the mechanism is not compression or swap and the pinned tier was earning its
  memory.

## What this does not claim

Not that the no-copy binding is correct or fast. Round 47 is testing whether
its page-unaligned base costs the remaining 2.3x between 16.4 GB/s and the
bench's 37 GB/s. This round only moves the bytes from a slower warm path to a
faster one, and it can only reach the page cache's 16.4 GB/s.
