# Round 69 - attribute the warm host half by phase

Written 2026-12-26, before any code change and before any measurement.
Numbered 69: 68 is recorded (`5af7bd6`, docs `97d87a2`), and no prediction file
above 68 exists.

## What round 68 left

Round 68 was instrument-only and found no fault: three measured runs completed,
0 command-buffer faults, 0 refused allocations, peak tier 72.4 of 80.0 GB. Its
KPI 1.206 tok/s (`steps [5326.42, 813.04, 829.16] ms`) is recorded with n=3 and
spread but is **NOT load-bearing** (cold run 1; 20.3% pooled relative sd).

On the two warm runs (100% expert-cache hits, 0 misses), the decode line splits
a 128-token step as:

| warm run | mean step | command-buffer wait | activations | readback |
|---|---:|---:|---:|---:|
| 2 | 813.04 ms/tok | 595.3 ms/tok | 83.3 ms/tok | 5.70 ms/tok |
| 3 | 829.16 ms/tok | 605.5 ms/tok | 84.5 ms/tok | 5.68 ms/tok |

That leaves **128.7-133.5 ms/token** (~16% of the step) in host work outside
every existing counter. `notes/the-host-half-nothing-attributes.md` named the
defect: the stat line has named counters for uploads, readbacks and waits, but
nothing times the Rust host work (buffer allocations, command encoding, KV
concatenation, host floats).

## The change

Instrument-only, opt-in via `INKLING_HOST_STATS=1` (default off, so every
currently registered arm is unchanged). A phase clock around the decode `feed`
loop records, per named phase, calls, wall seconds, and the nested deltas of the
existing counters: command-buffer wait (`dispatch_s`), activation upload
(`act_upload_s`), readback (`read_s`) and weight upload (`weight_upload_s`).
The residual `wall - wait - act - read - wup` is the phase's host-only cost.
The phase sample table is printed after the decode stat line, sorted by host
residual, with a reconciliation header. No kernel, dispatch size, arithmetic,
binding or binding policy changes.

Phases (contiguous spans of `feed`): `embed`, `attn_mix`, `attn_norm`,
`attn_proj4`, `attn_kv_prep`, `attn_clip3`, `attn_vnorm`, `attn_tau`,
`attn_kv_cache`, `attn_sink`, `attn_decode`, `attn_gate`, `attn_sigmul`,
`attn_out`, `attn_post`, `residual`, `ffn_mix_norm`, `ffn_router`,
`expert_prep`, `expert_draw`, `expert_encode`, `expert_submit`, `ffn_post`,
`head`.

The measurement command is the registered round 68 command plus
`INKLING_HOST_STATS=1`, with the frozen reader unchanged:

```
INKLING_EXPERT_PIN_GB=80 INKLING_WIRE_GB=80 INKLING_EXPERT_CACHE=0 \
INKLING_SITE_STATS=decode INKLING_EXPERT_STATS=1 INKLING_BATCH_SELFTEST=1 \
INKLING_HOST_STATS=1 \
python3 flashrsi/inkling2-stream-2/kpi_decode_tps.py --runs 3
```

## Predictions, with the witness that decides each

P1. **Counts and safety are unchanged by the timer.** Per token exactly **884
    command buffers, 2,340 kernels, 884 status reads**, and across selftest,
    warm-up and all three runs **0 command-buffer faults and 0 refused
    allocations**. Witness: the decode stat line and selftest lines.

P2. **The phase table reconciles with the existing accounting.** In each
    measured run, `sum(phase wait)` equals the printed command-buffer wait
    within 0.5%, `sum(phase act)` and `sum(phase read)` match the printed
    activation/readback seconds within 1%, and `sum(phase wall)` is 95-100.5%
    of the printed mean decode wall per token (the gap is timer overhead). On
    the warm runs the summed `rest` lands at **115-145 ms/token**, bracketing
    the 128.7-133.5 ms implied by round 68. Witness: the phase table header and
    rows, run by run.

P3. **Cold run 1 is dominated by `expert_draw` (tier filling), warm runs are
    not.** Run 1's `expert_draw` host residual is at least 90% of run 1's total
    rest (the 6,911 decode misses copy ~72 GB into the pin tier there), while
    in warm runs 2-3 `expert_draw` is **below 10 ms/token**. Witness: the
    `expert_draw` row beside the `expert cache N hits, M misses` clause in each
    run.

P4. **Warm host residual is concentrated in per-expert Metal setup/encoding and
    the KV concatenation.** On warm runs 2-3, the single largest host-rest row
    is one of **`expert_encode` or `attn_kv_cache`**, and those two rows
    together hold **at least 25% of warm rest**. Witness: the per-phase rest
    column sorted descending, in both warm runs.

P5. **The per-token KV concatenation is a real, measurable host cost.**
    `attn_kv_cache` (the 48 per-layer `kc`/`vc` `concat()` copies of ~0.4 GB per
    token at this context) reads **at least 5 ms/token** in each warm run.
    Witness: the `attn_kv_cache` row's rest ms/token.

P6. **KPI is not load bearing.** The timer is opt-in and adds no dispatch; the
    KPI is recorded with its n and spread for completeness only, and is not
    entered as a new best or regression.

## Falsifiers

- F1: **counts move from 884 / 2,340 / 884, or any fault/refused allocation
  appears.** The phase clock altered the engine path; the table is not
  admissible.
- F2: **a reconciliation in P2 misses its tolerance** (wait > 0.5% off, act or
  read > 1% off, or wall outside 95-100.5%). The phase map has a gap or double
  count; the missing/duplicated span is named before any lever is chosen.
- F3: **neither `expert_encode` nor `attn_kv_cache` is the largest warm-rest
  row, or their sum is below 25% of warm rest.** The host lever is a different
  phase; round 70 takes whatever row is largest instead.
- F4: **`attn_kv_cache` is below 5 ms/token** or **run 1 `expert_draw` is below
  90% of run 1 rest.** One of the named host mechanisms (KV copy or tier fill)
  is mis-sized; the phase table's numbers become the only claim.
- F5: **a prefill fault or device refusal blocks the three runs.** Then the
  round is void (not interpreted), the timer stays committed opt-in, and the
  next round resumes the same measurement.
