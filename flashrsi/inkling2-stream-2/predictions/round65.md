# Round 65 - wire the whole tier, instead of shrinking it to fit the wire budget

Written 2026-12-15, before the run. Numbered 65: 64 is recorded (`040126f`) and
no prediction file above 64 exists.

## The cause, bracketed by two rounds that never performed the experiment

Round 63 set `INKLING_EXPERT_PIN_GB=60` and measured a **74.0 GB** tier, because
round 62 had folded the capacity check into an eviction loop gated on
`prefill_budget > 0`. Overflow above the 60 GB `mlock` budget: **14.0 GB**.

Round 64 restored the check (`8f7ad7b`) and it works - `80.0 of 80.0 GB pinned`
on both warm runs - but it kept the pin budget at 80 against a 60 GB wire
budget. Overflow: **20.0 GB**.

With the machine-state factor controlled (round 64 run 2 sits at round 63 run
3's state: conv_taps 0.352/0.351, router 0.613/0.618, attn_decode 1.430/1.529,
three different shapes within 7%), the expert row moved:

| overflow above the wire budget | expert ms a buffer |
|---|---|
| 14.0 GB (round 63) | 5.020 |
| 20.0 GB (round 64) | 8.858 |

## Why the obvious fix is the wrong direction

The obvious reading of that table is "make the pin budget equal the wire
budget", i.e. `PIN=60, WIRE=60`, zero overflow. **The arithmetic refuses it.**
A tier entry that is not wired is paid for once, where it lives:

| where the page comes from | cost of one 10.02 MB slice |
|---|---|
| swap, internal volume (round 54 measured 5.23 GB/s) | **1.92 ms** |
| the model file, USB volume cold (0.3-0.4 GB/s recorded) | 25-33 ms |
| the model file, GPU-fault path (88 MB/s recorded) | **114 ms** |

Swap is 59x cheaper than a miss. And the decode touches 6,945 distinct slices =
**69.6 GB** (round 41), so a 60 GB tier covers 86% of it and would take about
**53 misses a token = 6.0 s a token** at the GPU-fault rate. Shrinking the tier
trades 20 GB of cheap swap for 10 GB of ruinous file reads.

So the lever is the other one: **raise the wire budget to the pin budget** and
leave the tier at 80 GB, which already covers the whole 69.6 GB the decode
draws.

## The change

No code. One env var, single-variable against round 64:

```
INKLING_EXPERT_PIN_GB=80   (unchanged)
INKLING_WIRE_GB=80         (was 60)
```

Everything else as rounds 63 and 64 ran it: `INKLING_EXPERT_CACHE=0`,
`INKLING_SITE_STATS=decode`, `INKLING_EXPERT_STATS=1`, eviction off
(`INKLING_PREFILL_PIN_GB` unset). No rebuild: `target/release/ds4-server` is
dated 11:41, the same minute as `8f7ad7b`, so the enforced check is in the
binary already.

## Predictions, with the witness that decides each

P1. **`80.0 of 80.0 GB pinned` AND `tier 80.0 of 80.0 GB wired (0 mlock
    failures)`, with the unwired sampled-page count at or near zero.** Round 64
    read `tier 60.0 of 60.0 GB wired` with the tier at 80.0. Witness: the pinned
    clause and the tier residency clause.

P2. **The expert row falls from 8.858 to 2.3-4.3 ms a buffer at matched machine
    state.** The floor is arithmetic: 3.849 GB a token over 48 buffers is
    80.2 MB a buffer, and at the offline bench's 36 GB/s that is 2.23 ms. Two
    arms, and they discriminate between the two live accounts of the row:
    - **below 3.0** - round 64's decomposition ("about 2.0 ms of the 4.264 is
      the eight situ_pair kernels, not weights") is wrong, and the row is
      bandwidth-bound;
    - **3.4-4.3** - that decomposition holds, and the weight part of the row is
      at the bench floor with nothing left to win.
    Witness: the `expert encoder (per token-layer)` row, read beside conv_taps,
    router_matvec_f32_x8 and attn_decode as the machine-state control.

P3. **Misses stay 0 and evictions stay 0 in both warm runs.** The tier is
    unchanged at 80 GB and eviction is off, so nothing about coverage changes.
    Witness: the `N hits, M misses` and `0 evictions` clauses.

P4. **The KPI lands at 0.98-1.20, and the round is NOT decided by it.** Round
    63's median run was 1,038.07 ms with the expert row at 5.020; round 64's
    matched run was 1,236.15 with 8.858. Taking the row to 3.5 removes
    (8.858-3.5) x 48 = 257 ms from 1,236 -> 979 ms = 1.02 tok/s. But round 63
    measured a 1.3-1.5x machine-state factor between runs of ONE configuration,
    which is larger than the effect predicted here, and with three runs and a
    positional median the KPI cannot resolve a 7% change. P1 and P2 are the
    round's real witnesses; P4 is recorded so it cannot be claimed afterwards.

## Falsifiers

- F1: **`mlock` failures above 0, or swap grows past its 25,600 MB total, or the
  host stalls.** 80 GB cannot be wired on a 137.4 GB host whose engine footprint
  is ~84 GB, and the experiment is void, not a result. Round 58 wired 60 GB with
  0 failures; 80 is the untested step.
- F2: **the expert row does not fall below 8.0 ms a buffer at matched machine
  state.** Wiring is not what the row costs, and the overflow account built from
  rounds 63 and 64 is refuted - two points that happened to line up.
- F3: **misses rise above 0 in a warm run.** The coverage arithmetic above is
  wrong and the 69.6 GB figure from round 41 does not describe this protocol.

## What this round cannot do

It does not touch the 980 command buffers (worth up to 194 ms a token on round
62's own 0.219 ms a buffer), the dense `q6_matvec_x8` row, or the ~27 minutes
every request spends re-prefilling because the inkling2 path has no KV reuse at
all. If it works it is worth 150-260 ms of a ~1,040 ms token.
