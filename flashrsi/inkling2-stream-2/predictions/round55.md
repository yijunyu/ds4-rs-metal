# Round 55 - is the warm decode reading the disk?

Written 2026-12-14, before the reader and before any sampling.

Numbered 55: rounds 51-54 are recorded or refuted; 51 is closed with the smoke
that already ran, and this is the next unclaimed round.

## The coincidence round 54 left standing

Round 54 measured the internal volume at **5.23 GB/s** (three offsets, 4.6%
spread) and observed that the engine's expert rate, **4.97-5.78 GB/s**, straddles
it. Round 53 measured the command-buffer round trip at **0.1881 ms** and priced
the whole dispatch layer at 238.7 ms/token, so 1.9-2.1 s of a token is not
round trips. Round 52 refuted the virgin page at 0.008 ms per dispatch. The
kernel, alone, does the same work at 35.89-38.30 GB/s.

What is left between 37 GB/s and 5.2 GB/s is a term nobody has measured
directly: **bytes actually leaving the storage stack during a decode**. Round
44 recorded `hits: 49152, misses: 0, slice_reads: 0` for a warm run, which says
the engine asked the volume for nothing - but a tier hit is a hash-map lookup,
not a residency proof (round 49's point), and a page that has been swapped out
answers a "hit" with a disk read.

## The measurement

No code change. The frozen reader runs exactly as rounds 43-48 ran it
(`INKLING_EXPERT_PIN_GB=80 INKLING_EXPERT_CACHE=0 INKLING_SITE_STATS=decode
INKLING_EXPERT_STATS=1`, `INKLING_SCRATCH_POOL=0` so the scratch pool is not a
second variable), and `iostat -d` samples every 5 s for the whole run. The
server's own prefill/decode boundary lines say which samples are decode.

The per-token disk figure is the sum of the sampled MB/s over the decode window
divided by the tokens generated in it. It is a lower bound on what the decode
reads, because a 5 s sample cannot resolve a 1.9 s token - which is why the
prediction below is a band and not a number.

## Predictions, with the witness that decides each

P1. **The warm decode reads 2.5-4.2 GB per token from storage** (round 44's
    3,848,601,600 B of expert bytes is the obvious candidate). Witness: the
    sampled read rate over each decode window.

P2. **The three steps land at 1.75-2.15 s and the median KPI at 0.46-0.57
    tok/s** - i.e. the campaign's own 0.471 is reproduced, and 9.167 GB/token at
    the measured storage rate is what sets it. Witness: the reader's steps.

P3. **Round 46's dense split is worth less warm than cold**: `q6_matvec_x8`
    0.7-1.4 ms and `q8_matvec_x8` 0.3-0.6, so the dense family is 0.25-0.45
    s/token against round 44's 0.65-0.69. Witness: those rows in the table.

P4. **Correctness holds**: rel <= 5e-5, cosine >= 0.999999, equal argmax.

## Falsifiers

- F1: the warm decode reads < 0.5 GB per token. Then the decode is not reading
  storage, the 5.23 GB/s coincidence is spurious, and the 7x between the engine
  and its own kernels is still unexplained.
- F2: a step outside 1.75-2.15 s or a median outside 0.46-0.57 - the round then
  reports the new KPI rather than reproducing the old one.
- F3: the reader exits non-zero, or does not finish inside the lease.
- F4: a probe position past rel 5e-5.

## What this round cannot do

It cannot make the KPI larger. If P1 holds, the campaign's next lever is not a
kernel, a binding or a command buffer - it is the number of bytes that have to
leave storage per token, and the only ways to move that are to hold more of the
190 GB resident or to read fewer of it.
