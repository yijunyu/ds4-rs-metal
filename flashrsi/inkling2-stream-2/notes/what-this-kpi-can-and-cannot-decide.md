# What this KPI can and cannot decide, and where to place a prediction instead

Written 2026-12-15 after round 65, on the operator's question: why do the rounds
keep recording unrealised predictions. The answer is not that the mechanisms are
wrong. It is that most predictions were placed on an instrument that cannot
resolve them.

## The instrument's own noise, measured

Two rounds have run the same configuration twice in their warm runs, so the
spread is measurable rather than assumed:

| round | warm runs (ms) | mean | sd | relative | ratio |
|---|---|---|---|---|---|
| 63 (tier 74 GB, WIRE=60) | 752.06, 1038.07 | 895.06 | 202.24 | 22.6% | 1.380 |
| 65 (tier 72.4 GB, WIRE=80) | 880.84, 1136.61 | 1008.72 | 180.86 | 17.9% | 1.290 |

**Pooled relative sd of one run: 20.3%** (n = 2 a round, 2 rounds). At 2 sigma
this instrument resolves **41%**. Round 65's reading moved -8.6%; against a
declared 20.3% that is **not significant**, and no amount of after-the-fact
argument should have been needed to say so.

## A structural bias on top of the noise

The statistic is the median of three measured runs. **Run 1 is always the tier
fill run and is always the largest of the three**, so

> median{fill, warm_a, warm_b} == max(warm_a, warm_b)

identically, every round. Round 63: {9295.48, 752.06, 1038.07} -> 1038.07.
Round 65: {4171.05, 880.84, 1136.61} -> 1136.61. Both are the WORSE warm run.
This is not noise; it is the same bias in the same direction every time, and it
is why round 62 and round 63 agreed to 0.013% - they both landed on the worse of
two runs, which is a reproducible place to land, not a reproducible measurement.

## What is NOT being changed

**The target stays at 6.49 and the KPI, reader and protocol stay as they are.**
6.49 is DeepSeek-V4.1-Flash's measured value on this same instrument and
statistic; it is the reason the campaign exists. The four `contract_replaced`
signals in `flashrsi/meta.jsonl` each record a re-cut that a MEASUREMENT forced
("forced by a measurement, not by taste"). Rounds failing is not such a reason.
Rounds 1-65 stay comparable.

Also not done: hand-adding `se` or `kpi_deterministic` fields. `crsi sim record`
accepts `--trials` and has no `--se`, and `kpi_deterministic` does not appear in
the binary's strings at all, so the charter key that `meta`'s `no_uncertainty`
signal names may not be read by the crsi on PATH. A field invented in a
tool-owned record does not survive the next write.

## The rule this note sets, from round 66 on

1. **No prediction is placed on a KPI movement smaller than 41%.** A predicted
   KPI band is still recorded, because a prediction that cannot be claimed
   afterwards is worth writing, but it is marked `not_load_bearing` and it is
   not what decides the round.
2. **The round is decided by the per-kernel table**, where the three light
   kernels used as a machine-state control - `attn_decode`,
   `router_matvec_f32_x8`, `conv_taps` - agreed to **7%** between round 65 run 2
   and round 63 run 3, and to 8.4% between round 65 run 3 and round 63 run 3.
   A 7% instrument can decide the 10-20% effects this campaign produces; a 41%
   one cannot.
3. **Every recorded verdict carries its n and its spread** in the observation,
   plus `--trials`, so a later round does not have to re-derive the noise.
4. **The control-free ratio is reported** wherever a kernel row is claimed: the
   row divided by a kernel on the same queue that does not touch the same
   memory. For the expert row that is `expert encoder / conv_taps` - 18.60 and
   14.30 in round 63, 10.73 and 11.73 in round 65 - which needs no normalisation
   because both are command buffers in the same run.

## Why this fixes the symptom

`crsi meta show` carries 151 signals, of which **33 are `magnitude_miss`** -
`predicted +250, observed +0`, `predicted +0.8, observed +0`, `predicted +350,
observed +5.2` - and **23 are `no_uncertainty`**, "verdict improved recorded with
no se/t/n: the size of the noise is unknown". Across campaigns the repeated
failure is not direction and not mechanism: it is magnitude, predicted against an
undeclared noise floor. Declaring the floor and moving the bet to the finer
instrument addresses both counts at once.
