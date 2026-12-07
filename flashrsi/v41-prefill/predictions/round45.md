# v41-prefill round 45 -- prediction (written before measuring)

Is reading the whole 256-expert set a layer **waste**, or exactly right?

## Why this is the last lever on the read

Round 44 closed the bandwidth lever: 0.62 GB/s is this pattern's ceiling, freeing
the inert 8-way parallelism bought nothing, and at the best rate seen the KPI
ceiling is ~300 against a target of 324. So the target cannot be reached by reading
**faster**. Only by reading **less**.

## The arithmetic, written before the measurement

1018 tokens x top-6 = **6,108 draws** from 256 experts. Under uniform routing:

| | |
|---|---|
| P(a given expert never drawn) | **4.1e-11** |
| expected unused experts | **1.06e-8** |
| mean tokens an expert | **23.9** |

**So if routing is anywhere near uniform, the union is all 256 and the full-set read
is correct, not wasteful.** The byte lever exists only if routing is heavily
concentrated.

## Why a counter and not the proxy

The existing `[map0]` line prints `tpe_max`, which is a **one-sided** proxy: a max
near 23.9 proves near-uniform routing and hence a full union, but a large max says
nothing about how many experts went unused. So the union is **counted** --
`tpe_v.iter().filter(|c| c > 0).count()` -- in the diagnostic that already walks
those counts, behind the flag that already gates it. One line, no hot path.

## Prediction

**This predicts against my own interest.** A full union closes the campaign's last
read lever, and that is what the arithmetic says to expect.

- metric: expert union as a fraction of 256, per layer, at K=1018.
  magnitude **1.00**, band 0.90-1.00.
- secondary: `tpe_max` in the 35-70 range -- above the uniform mean of 23.9, since
  real routing is never flat, but nowhere near the hundreds that concentration would
  need.
- falsifiers, meanings fixed now:
  - **union below 0.70**: a real byte lever exists. 30%+ of each layer's expert
    bytes are read and never used, and the per-expert no-copy slice path the decode
    side already uses (`raw_expert` -> `cached_q8_0_raw_buffer`) is the mechanism to
    reach for. This would reopen the target.
  - **union at 1.00**: the full-set read is optimal at this chunk size, the read
    lever is closed on both axes, and what remains is **not** a read question at all
    -- it is the number of passes. Three 43-layer passes were observed in round 44's
    run against one in round 42's, and the harness's own note describes a seeding
    phase, a warm-up prefill and a measured prefill. **Which of those the KPI charges
    for is then the question, and it is a harness question, not an engine one.**
  - **union at 1.00 but `tpe_max` in the hundreds**: routing is concentrated *and*
    the union is still full, which means a popularity-ordered partial read could not
    help either -- the tail is thin but present, and you cannot skip bytes you
    occasionally need.
- not claimed: that a byte lever, if found, is implementable. The decode path's
  per-expert slices work because decode touches ~15 MB of active experts; a 1018-token
  chunk touching all 256 is a different access pattern, and round 44 just showed that
  a structurally correct reading does not license a performance prediction.
