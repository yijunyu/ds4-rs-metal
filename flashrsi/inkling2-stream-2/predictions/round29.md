# Round 29 - residency is the lever, but the copy is not: prefetch-only, with the volume measured

Written 2026-12-13, before the KPI run. Round 28 measured the median step at 4,926.54 ms
(0.203 tok/s, up from 0.184). Its decode counters: 1,236 command buffers carry 2,340
kernels per token, the step is 94.5-96% command-buffer wait, and after the no-copy binding
the 384-slot cache's "hits" only save a buffer registration - the bytes are whatever the OS
page cache happens to hold.

The hypothesis: the step is mostly drive. One token draws 384 expert slices, 3.85 GB. If
that were served from RAM the step would be the 8-token frame's warm 1,270 ms; it is 4.9 s.

## Witness 1: serial resident copy - refuted

Copy each missing slice into a fresh Metal buffer (`new_buffer_with_data`), raise the
budget to 64 slots/layer (3,072 slices, ~31 GB). A 24-token request measured **12.29
s/token** (wall 294.9 s): 65.7 s of command-buffer wait plus **229 s of host copy** for
3,895 misses (39 GB) = **0.17 GB/s**.

## Witness 2: 12-thread copy - refuted

`dd` on the model volume: **0.391 / 0.303 GB/s** cold at two offsets, and four concurrent
1.5 GB readers aggregate **~0.35 GB/s** (`122 / 121 / 103 MB/s`). The volume is USB and
0.40 GB/s is its ceiling. A 12-thread mmap->Metal copy reached **0.24 GB/s** (10.40
s/token on the same 24-token request), so the parallel copy does not reach the drive, and
the 31 GB of anonymous buffers displaced the page cache that had been serving ~62% of the
bytes. A copy-based cache reads 161 GB per request at 0.24 GB/s = 671 s; round 28's
no-copy path reads it at the fault path's effective rate for 500 s of wait.

Residency is still the only lever - the bytes have to come from somewhere - but the way to
get residency here is to ask the kernel, not to copy.

## Witness 3: back to no-copy, plus readahead

Same 24-token request, 384 slots, no-copy binding, `MADV_WILLNEED` on each drawn slice
before encoding (the read then overlaps the layer's non-expert kernels):

| config | step(engine) | wait | hit | OS-resident |
|---|---|---|---|---|
| prefetch off | 2,154.91 ms | 46.8 s | 22.7% | 99.0% |
| prefetch on  | 1,649.50 ms | 33.1 s | 22.7% | 100.0% |

Both are far below the copy path, and the prefetch-on run is 23% below prefetch-off - but
the two runs differ 5x in prefill time (71.5 s vs 14.5 s) and both sit at ~100% residency
from the previous witnesses' 40-90 GB of reads, so this pair prices the state, not the
mechanism. The frozen reader, whose 128-token union is ~165 GB, is the only instrument
that can say.

## Prediction, with the witness that decides each

P1. **Correctness unchanged.** Probe rel <= 5e-5, cosine >= 0.999999, argmax equal; the
     8-token frame returns the identical four tokens.

P2. **Prefetch is a small win at the protocol's scale**: the median step lands at
     **4.4-4.9 s**, i.e. **0.204-0.227 tok/s** (round 28: 4.927 s / 0.203), because the
     OS already read-aheads on fault, so the prefetch mostly removes fault-by-fault
     stalls rather than bytes.

P3. **Every request stays inside 3,600 s** (prefill ~1,700 s + 128 x <= 4.9 s = 2,327 s).

P4. **The page-cache residency of the drawn slices is 55-80%** in the measured runs
     (round 29's mincore sample), i.e. the OS is already the cache, and the remaining
     1.5-2.0 GB/token at 0.40 GB/s is the step's I/O floor.

## Falsifiers

- F1: median step >= 4.93 s (KPI <= 0.203) - prefetch is neutral, and the next lever is
  the 1,188 single-kernel command buffers of the non-expert path (the 1.27 s compute
  floor), not the expert stream.
- F2: probe or frame changes - the binding or the readahead changed arithmetic.
- F3: reader exit 3 (bind, timeout, transport) - the protocol did not finish.
- F4: median step <= 4.2 s (KPI >= 0.238) - the band is refuted low; overlap buys more
  than predicted.
- F5: any request over 3,600 s - the prefetch's synchronous readahead stalls the host.

## What this round does not claim

Not the target, and not that the target is reachable on this host. The arithmetic that
this round's own measurements establish: 3.85 GB of expert bytes per token against a
0.40 GB/s volume is ~9.6 s/token if nothing is cached; at the measured ~62% residency the
I/O alone is 3.7 s/token; and the fully resident compute floor is the 8-token frame's
1.27 s/token (0.79 tok/s). 6.49 tok/s would need 3.85 GB served in under 0.6 s, i.e.
6.5 GB/s of expert bandwidth or ~95% residency of a 165 GB union on a 128 GB host.

## Late witness: the window half of P1

The 1,150-row window comparison was SIGKILLed (exit 137) during the KPI run by memory
contention from the parallel reader this round had to stop. It completed after the reader:
global **1,150 visible rows, rel 1.784e-6** and sliding **1,024 rows, kmin 126, rel
1.672e-6**, cosine 1.0 at both - identical to rounds 27 and 28, so P1's window half is
realised as well. The probe's own 12-token walk took 234.7 s (19.56 s/token) with 4.5 GB
of free pages left after the reader, which is memory pressure, not the mechanism.
