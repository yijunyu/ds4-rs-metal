# Round 39 - the shape of the step distribution: stable level or bimodal machine

Written 2026-12-13, before the edit is measured.

Round 38's three runs at one configuration averaged 8.42 / 3.15 / 1.80 s per
token. A mean cannot say whether the middle number is a stable level that run 3
beat, or a bimodal machine that run 2 sampled badly. Round 34 already saw a 2.9x
spread between consecutive requests at fixed configuration, and round 37 saw a
75% spread between two zero-I/O runs, so this is now the campaign's limiting
uncertainty: every band it writes is narrower than its own instrument's spread.

## The instrument

`step_us_samples` records every decode step and the stats line now ends with
`per-token step min <ms> p50 <ms> max <ms>`. The witness also samples `vm_stat`
every 10 s across the request (swapouts, compressions, pageins) so a slow token
can be matched to a memory event rather than assumed to be one.

One process, `INKLING_EXPERT_PIN_GB=80`, 1,135-token prompt, 128 greedy tokens,
**two requests**: request 1 pays the tier (round 38: 8.42 s mean), request 2 is
the steady state (round 38 runs 2-3: 3.15 and 1.80 s). Request 2 is the one whose
shape decides the next lever.

## Predictions, with the witness that decides each

P1. **Request 1 is front-loaded**: mean 7.5-9.5 s, max 11-14 s (the first token
     draws ~384 new keys, as the 12.2 s warm-up token did), min <= 2.5 s once
     the drawn set stops growing.

P2. **Request 2 is within-run bimodal**: p50 1.7-2.2 s, max >= 2.8 s, min
     <= 1.5 s, i.e. a spread of at least 1.0 s inside one run, with at least 4
     tokens above 2.5 s.

P3. **The slow tokens are memory events**: `Compressions` rises by >= 50,000
     pages and `Swapouts` by > 0 across request 2, and the slowest tokens fall
     inside the sampling intervals where those counters move.

P4. **The tier still holds**: request 2 reports 0 misses, 0 slice reads and the
     same 69.1 GB pinned, with host <= 0.3 s/token.

## Falsifiers

- F1: request 2's spread (max - min) <= 0.5 s - the distribution is tight and the
  run-to-run spread is machine state; the next lever is kernel execution, not
  memory.
- F2: `Compressions` rises by < 50,000 and `Swapouts` stays 0 - the memory-event
  hypothesis is dead and F1's reading stands.
- F3: probe, window or frame changes (not rerun by this round).
- F4: a request over 3,600 s or the process killed.

## What this round does not claim

Not a KPI round: one process, two requests, no reader. It claims only the shape of
the distribution that the KPI's median is drawn from, and it decides between the
two remaining levers - memory pressure against the 69.1 GB tier, or the ~2,340
kernels per token that the tier cannot make cheaper.
