# Round 41 - which of the ~1,236 round trips the 1.5 s wait sits in

Written 2026-12-14, before the measurement. No code change this round: the
instrument already exists (`INKLING_SITE_STATS=1` prints a per-kernel row of
command buffers, seconds waited and ms per command buffer, added when round 35
needed an unperturbed A/B) and has never been run at the protocol length on the
pinned configuration.

Round 40's warm step is 1,779-1,902 ms with **0.245-0.284 s of host work and
1.53-1.62 s of command-buffer wait**, over 158,208 command buffers and 299,520
kernels per 128-token run: 1,236 round trips and 2,340 dispatches per token.
That wait is now ~86% of the KPI's step and it is the only term left that
matters.

Two mechanisms are consistent with it and they call for opposite work:

- **Round trip**: each `run` call commits and waits, so a ~0.5 ms kernel still
  costs a full sync. Then the fix is to encode independent dispatches into one
  command buffer - the four projections from one input, the three clips, the
  sink matvec - and the expert encoder already shows the pattern (24 kernels in
  one buffer per layer).
- **Work**: the expert buffer's 24 kernels (8 experts x gate_up/situ/down at the
  drawn width) really take ~20 ms, or `attn_decode`'s 1,150 visible rows really
  cost milliseconds, and the fix is inside those kernels.

Round 35 priced the dense graph at 943.82 ms/token with no expert drawn at all,
which puts the expert term near 0.9 s but says nothing about the split between
the dense round trips and the expert buffer.

## The instrument

One process, `INKLING_EXPERT_CACHE=0`, `INKLING_EXPERT_PIN_GB=80`,
`INKLING_SITE_STATS=1`, two requests: 1,135-token frozen prompt, 128 greedy
tokens. Request 1 fills the tier (6,561 misses, ~4.1 s/token of wait that is
read, not dispatch), **request 2 is the one interpreted** (0 misses, 0 reads).

The site table covers only the dense path: the expert command buffer calls
`record_dispatch` and not `record_site`, so its wait appears in the decode line's
total and not in the table. The difference is the expert term, measured for the
first time.

## Predictions, with the witness that decides each

P1. **The dense half is round-trip bound**: the site table totals 40-90 s over
     request 2's 128 tokens (0.31-0.70 s/token) against the line's ~1.55 s, i.e.
     **0.3-0.7 ms per dense command buffer**, and the 48 expert buffers per token
     carry the other 0.85-1.25 s at 18-26 ms each.

P2. **The heavy dense site is a real kernel**: the largest row is
     `attn_decode` or a `q8_matvec`/`mv*` projection at 15-35% of the dense wait
     and 1.5-4.0 ms per command buffer; at least ten rows sit in 0.3-0.7 ms.

P3. **No dense row exceeds 5 ms per command buffer** and no row exceeds 40% of
     the dense total, so batching the independent dense dispatches is worth
     >= 0.2 s/token on the arithmetic alone.

P4. **The numbers round 40 measured reproduce**: request 2's step is 1.7-2.0 s,
     p50 1.5-1.9 s, 49,152 hits, 0 misses, 0 slice reads, 69.0-80.0 GB pinned,
     host <= 0.3 s/token.

## Falsifiers

- F1: dense total < 20 s (0.16 s/token) - the dense path is nearly free, the
  expert buffer is the whole wait, and batching dense dispatches would pay < 0.1
  s/token.
- F2: dense total > 130 s - the dense kernels are work-bound and batching them
  buys nothing; the next lever is inside a kernel.
- F3: one dense row > 5 ms per command buffer and > 40% of the dense total -
  that kernel, not the round-trip count, is the lever.
- F4: request 2's step outside 1.7-2.0 s, or its hits/misses/reads differ from
  49,152 / 0 / 0.
- F5: the frame's four tokens change (not rerun this round).

## What this round does not claim

Not a KPI round and not a speedup: it prices the 1.5 s wait of a 1.78 s step and
chooses between batched encoding and a kernel rewrite. The prediction that the
KPI moves is round 42's, and its size is whatever this table says is available.
