# Replan: the denominator, three ceilings, and a KPI set that costs minutes

Records only. No measurement, no round claimed, no code changed. Written
2026-12-14 while round 48's reader holds the device.

Produced by a replanning pass (fable-5.2) over `sim.json`'s 24 entries, the four
notes, `predictions/round44-48.md`, `kpi_decode_tps.py`, `inkling2_session.rs`
and `spec.json`. Every number below was re-derived independently before being
written here; what was checked and how is marked.

## 0. The thing 48 rounds never computed

The campaign optimises a **rate** and never computed its **denominator**. Parsed
from the GGUF tensor headers (metadata region only), Inkling-2-Small UD-IQ2_XXS
reads **9.167 GB of weights per decode token**:

| per token | GB | share |
|---|---:|---:|
| routed experts (8 of 384, x48 layers) | 3.849 | 42% |
| `attn_q` + `attn_gate` + `attn_output` (Q6_K x40, Q8_0 x8) | 3.509 | 38% |
| `output.weight` (Q6_K, 201,024 rows) | 0.760 | 8% |
| `ffn_gate_inp` router (F32, 7.078 MB x 48) | 0.340 | 4% |
| `attn_k` / `attn_v` / `attn_rel` (Q8_0) | 0.662 | 7% |
| conv, norms, sinks | 0.047 | 1% |
| **total** | **9.167** | |

VERIFIED: the parse reproduces the campaign's own recorded
`expert_bytes_per_token_at_zero_hits = 3,848,601,600 B` exactly, and the total
tensor bytes 190.572 GB against the charter's 190.584 GB shard set.

**Forty-eight rounds have worked on the 42% and have never priced the 58%.**

### A correction to rounds 45 and 47 that falls out of this

Those rounds used 9,538,560 B per expert (5,474,304 gate_up + 4,064,256 down),
which is **blk.0's** figure. The recorded per-token total divided by 48 x 8 is
**10,022,400 B**, 5.07% larger, because the layers span four quantisation types.
So the engine moves 80.18 MB per layer-token, not 76.31, and its measured rate
is **4.67-6.44 GB/s**, not the 4.45-6.13 those records state. The gap against
the bench narrows from 5.92-8.17x to **5.77-7.95x**. The conclusions do not
change; the figures should be read with this correction.

## 1. Three ceilings, each with a receipt

VERIFIED by arithmetic from measured quantities:

- **6.49 tok/s = 154.1 ms/token**, so 9.167 GB must move at **59.5 GB/s with
  zero time for anything else**. `attn_decode` alone is a measured 70 ms/token,
  so with attention unchanged the weights have 84 ms: **109 GB/s**. The real
  requirement is **80-110 GB/s**, i.e. 10-14% of this host's 800 GB/s peak.
- **The current kernels cap the KPI at 4.10 tok/s.** The best rate this campaign
  has ever measured for its own kernels, anywhere, is 37.6 GB/s
  (`expert_matvec_bench`, resident buffers, bit-exact, +/-2.4% across sessions).
  9.167 GB at 37.6 GB/s is 243.8 ms = **4.10 tok/s** - with zero dispatch
  overhead, zero host work, zero attention and one command buffer per token.
- **The current dispatch count caps it at 2.3-3.0 tok/s.** The cheapest rows in
  round 44's decode table are kernels doing essentially no work -
  `mix_apply` 0.268 ms/buffer, `conv_taps` 0.286, the unnamed tail 0.352 - so
  0.27-0.35 ms is the round-trip floor. 1,236 buffers x 0.30 ms = **371 ms =
  2.70 tok/s with every kernel made free.**

Taken together, **the current engine with its current kernels cannot exceed
about 1.6 tok/s** (371 ms of round trip + 244 ms of kernel). Today's 0.491 is
3.3x below its own structural ceiling, and that ceiling is 4x below target.

### The target is also 19% overstated, and that is checkable

6.49 is llama.cpp's figure for DeepSeek-V4.1-Flash on this host. By the same
parse and the same rule, V4.1-Flash reads **7.690 GB/token**, so llama.cpp
achieved **49.9 GB/s**. Inkling-2-Small reads 19% more. At the reference
engine's own achieved bandwidth, this model serves **5.45 tok/s**.
`loops.json` declared the prior before round 1 - "activates 8 of 384 experts per
token (~3.85 GB), so the streaming engine must read more per token" - but
counted only the expert term and never finished the arithmetic. The dense term
is larger than the expert term.

**The goal is NOT moved.** 6.49 stays the headline. These three ceilings are
recorded beside it, with receipts, so a round can say which one it is working
against.

## 2. Where this contradicts notes in this directory

**`correction-memory-placement-is-not-closed.md` is wrong, and the number that
decides it is in the source, not in a new measurement.** VERIFIED: the six
attention projections are bound once at session open by `mk()`
(`inkling2_session.rs:466`, `new_buffer_with_data`), so 5.3 GB of dense weights
are resident anonymous `StorageModeShared` - no mmap, no no-copy binding, no pin
tier, no page cache, never evicted, never re-bound. **They still run at
9.2-11.4 GB/s against the same bench's 37.6**, a 3.3-4.1x gap of exactly the
same class as the expert row's. A mechanism cannot explain a gap that appears
identically on weights where the mechanism does not exist.

That note's factorisation into "2.3x structural x 2.7-3.7x placement" therefore
does not hold. Its placement term rested on one row - `warmup_table_1token`, 48
buffers of a single token - whose own dense rows moved 3.8-4.7x the OTHER way
(q6 13.21 vs 2.806 ms, q8 3.628 vs 0.960). Four rows moving one way and one row
moving the other is a comparison of machine states, not of byte placement.
Placement is at most the residual between the expert row's 4.67-6.44 GB/s and
the dense rows' 9.2-11.4, i.e. at most ~1.8x, and testing even that costs
seconds offline.

**Round 46's root cause is right for the wrong reason.** `sim.json` entry 22
says the dense loss is occupancy because "q6 8.9 GB/s against q8's 33 GB/s at
the same shapes". They are not the same shapes: q6 averages 23.22 MB per
dispatch and q8 8.24 MB, and **both run at 8.6-9.2 GB/s** once header bytes are
used. The occupancy conclusion survives on better evidence: one thread per row
over 4,608 rows is 18 threadgroups on a 64-core GPU, and 37.6 x 18/64 =
**10.6 GB/s** against the measured 9.2-11.4 - inside the bench's own spread.

**Round 35 was premature, not wrong.** Attention is 70 ms = 3.8% of today's
step, so closing it was correct. At a 154 ms token it is **45% of the budget**.
The split kernels, in the tree and off by default, become material at the last
stage, not now.

**`residency-is-neither-the-mechanism-nor-a-valid-instrument.md` stands.**

## 3. The honest reachable figure

| stage | change | step | tok/s |
|---|---|---:|---:|
| now | | 1.90-2.04 s | 0.49-0.53 |
| A | layer-batched command buffers (1,236 -> ~50/token), intermediates on device | 1.45-1.60 s | 0.63-0.69 |
| B | dense projections at x8 occupancy (9-11 -> 25-30 GB/s) | 1.10-1.25 s | 0.80-0.91 |
| C | expert command-buffer shape fixed | 0.55-0.70 s | 1.4-1.8 |
| D | router bound once, F32 row at bench rate | 0.48-0.62 s | 1.6-2.1 |
| E | every weight byte at the measured 37.6 GB/s | ~0.34 s | **~2.9** |
| F | matvec rewrite to >= 75 GB/s (nothing here has measured > 37.6) | ~0.22 s | ~4.5 |
| target | | 0.154 s | 6.49 |

**6.49 is not reachable by kernel-level work, and not reachable by this engine
at all.** Three of the four early stages are architectural. Perfect execution of
all of them stops at ~2.9 tok/s. The honest reachable figure for the next 10-15
rounds is **1.5-2.9 tok/s, i.e. 3-6x today**; 6.49 additionally needs a dequant
matvec 2-3x faster than anything measured in this repository.

## 4. The KPI set

Replace the instrument, not the goal. The present reader costs ~2 h, is 57-88%
prefill which it cannot see, has failed 3 of the last 6 rounds, and resolves
0.035 tok/s - the same size as most effects it has been asked to measure.

- **K0 headline, definition unchanged, estimator fixed.** Same fixture, same 128
  greedy tokens; run measured requests until the last two agree within 2% (cap
  5) and report the converged mean with `n` and `se`. Cost 2.0-3.5 h. Noise
  +/-0.035 tok/s today, converged-mean se ~0.01. Blind to prefill and to
  anything under 0.03 tok/s. **Milestones only**: every 4th-5th round, or when a
  round predicts >= 0.15 tok/s.
- **K1 short-prompt warm step - the everyday instrument.** Two requests of 24-32
  tokens on a 14-token prompt in one process; report request 2's per-token p50
  and mean. Justified by the campaign's own records: round 37 measured a
  14-token prompt at **1,995.05 ms/token** and round 43 a 1,135-token prompt at
  **2,035.76 ms** - **2.0% apart**, because 9.167 GB of weights dwarfs the KV
  window and the whole attention row is <= 73.5 ms. Cost: prefill 70-110 s
  instead of 1,545-3,145 s, so **8-12 min per A/B instead of 2 h**, and the
  3,600 s timeout stops being the binding failure mode. Noise NOT yet
  characterised - that is R51's first job. Blind to the context term and to
  anything scaling with the drawn-set size.
- **K2 offline kernel rate** (`expert_matvec_bench`, extended to the dense
  shapes, the 201,024-row head, the F32 router and the engine's own 24-dispatch
  shape). **10 s, no model, no lease.** Noise 1.0% within a session, 2.4%
  across. Blind to everything the engine adds around the kernel - which is why
  it is the right baseline to difference against.
- **K3 achieved bandwidth**, derived and free: `9.167 GB / warm step`, and per
  row `header bytes / row seconds`. Makes every round commensurable with the
  37.6 GB/s kernel ceiling, the 49.9 GB/s reference and the 59.5 GB/s
  requirement. **This should head every round record.**
- **K4 host time per token** (step minus command-buffer wait, already printed).
  Free. Currently 0.25-0.29 s = 1.6-1.9x the whole target budget.
- **K5 command buffers and kernels per token**, already counted, deterministic,
  and a hard bound on K0: `tok/s <= 1/(cb_per_token x 0.30 ms)`. Today 1,236,
  so <= 2.7.

Promotion rule: a round may claim K0 only if its K1/K2/K3 witnesses predicted
the K0 move first. K1-K5 are the instruments; K0 is the audit.

## 5. The next rounds, by return per unit of risk

- **R49 - round-trip constant and dispatch-shape sweep. Offline, ~2 min.**
  (a) a 1-thread no-op kernel over 1,000 commit+wait cycles - the campaign has
  never measured its own round-trip floor and 1,236 of them per token is its
  largest structural number; (b) the engine's exact expert shape, 8 x (gate_up,
  `situ_pair`, down) on one encoder with per-iteration allocation, against the
  same 24 dispatches with buffers allocated once, against 8 per buffer.
  Predicted: no-op 0.15-0.35 ms; engine-shape arm 2.5-4x the 8-dispatch arm.
  **Falsifier that matters**: if all shape arms land within 10%, the expert gap
  is neither barriers nor allocation, and only then is a pin-tier A/B worth
  device time.
- **R50 - dense shapes offline, ~1 min.** Q6_K/Q8_0 projections at 1 thread/row
  vs x8, the 201,024-row head, the F32 router. Predicted 1-thread/row 9-12
  (the occupancy model says 10.6), x8 25-35, router >= 20 GB/s offline against
  2.06 in-engine. Settles rounds 46 and 48's dense predictions - which have cost
  three failed reader attempts - in 60 seconds.
- **R51 - adopt K1 and publish its noise. ~15 min device.** Five consecutive
  24-token requests on a 14-token prompt, `INKLING_SITE_STATS=decode`; publish
  mean, sd, se and the per-row table, and difference against round 43's
  long-prompt table to measure the context term directly. Falsified by sd > 10%
  or a step outside +/-10% of the long-prompt band - in which case say so, and
  cut the round count because every later round stays expensive.
  **Run this before any engineering round.**
- **R52 - layer-batched command buffers. The architectural change.** One encoder
  per layer with `memory_barrier_with_resources` (the pattern `run_chained`
  already proves correct) and intermediates kept in device buffers; drop the
  per-primitive `read()` -> `Vec<f32>` -> re-upload cycle. 1,236 -> ~50 buffers
  per token. Predicted tail 0.26 -> <= 0.04 s, host 0.25-0.29 -> 0.05-0.10 s,
  step 1.45-1.60 s. Band deliberately conservative: the existing 24-dispatch
  expert buffer is proof that batching alone does not deliver the bench rate.
- **R53 - bind the router once.** `densify` calls `f32_buf` every layer every
  token, so the engine memcpys **340 MB/token** of F32 router weights into fresh
  Metal buffers. Too small to score at K0's resolution; fold into R52 and score
  on K4, which is deterministic.
- **R54 - expert command-buffer shape, informed by R49.** Reuse
  `xb`/`g_buf`/`h_buf`/`y_buf` across the 8 experts (1,152 allocations/token ->
  4) and stop sandwiching the nine-threadgroup `situ_pair` between full
  barriers.
- **R55 - the matvec rewrite.** Simdgroup-cooperative dequant, measured offline
  only. **Gate: if the offline bench does not pass 50 GB/s, 6.49 is formally
  unreachable and the campaign records the ceiling instead of chasing it.** The
  only round on this list that can reach the target, and the only one whose
  failure is informative about the goal.

### Not worth a round

- **Round 48 as written** (pin tier off, measured by the 2 h reader). Its own
  arithmetic needs 73 GB of drawn slices and a 132 GB prefill working set
  resident at once in 128 GB. They cannot be, so the expert row lands somewhere
  in 4.65-29.96 ms/buffer depending on what gets evicted - a band that straddles
  its own falsifier. The volume reads at 0.3-0.4 GB/s, so the downside is round
  35's 10 s/token, a 20x regression, for a two-hour measurement with a 50%
  instrument failure rate. **Reduce it to a K1 A/B: 10 minutes, both arms in one
  process, after R49/R50.**
- Any further residency or `mincore` instrumentation. Closed by the records.
- Address-space arms (constant vs threadgroup): 4-10%, inside the estimator.
  Keep the threadgroup variant as free tuning; do not spend a round.
- Page alignment, no-copy binding, file mapping: 1.0% spread, tighter than the
  bench's own reproducibility. Closed.
- Attention splitting: correctly closed at 3.8%. Re-open at stage E.
- LRU cache-slot sweeps: superseded by the pin / no-copy path.
- Prefill work inside this campaign: K0 is blind to it by charter, so it cannot
  be scored here. R51 removes it as an obstacle without making it a goal.

## 6. Methodology: what produces 16 realised of 46

- **(a) Bundling.** Claim-level the campaign is 202/64 = 76%; prediction-level
  35%. Entry 13's P1 is a step band AND a run-1 band AND a miss count AND a
  pinned-bytes figure AND a per-request time limit. Entry 15's P3 was scored
  unrealised over an eviction-counter clause while the action beat its own band.
  **One prediction = one scalar, one band, one witness; secondary expectations
  are "expected", not scored.** This alone moves the rate without changing an
  engineering decision, and stops `stop_consecutive_unrealised: 2` firing on
  bookkeeping.
- **(b) Bands derived from quantities the round cannot see.** Round 36 predicted
  <= 1.4 s and measured 11.5 s; round 42 predicted 1.35-1.65 s and measured
  2.78 s; round 40 predicted 0.36-0.50 and measured 0.526 with both falsifiers
  missing in the favourable direction. **Every band must come from a measured
  decomposition of the thing predicted, and must name which term it changes and
  which it holds fixed.** With K3 this is mechanical: predict a row's GB/s, and
  the step follows by arithmetic.
- **(c) Instrument and action in the same round.** Round 41 predicted a
  decode-only table and got a process-cumulative one; round 44 had to rebuild
  the instrument and then recorded a KPI move it could not claim. **An
  instrument round makes no KPI claim; an action round may not modify its
  instrument.**
- **(d) No uncertainty, ever.** Rounds 39-44 carry `n: null, se: null` and crsi
  has emitted five `no_uncertainty` signals. That is how round 40's +0.209
  survived four rounds. **`n` and `se` mandatory; a round without them is
  `inconclusive` by construction.**
- **(e) Two variables per reader run.** Round 48 carries the tier removal AND
  round 46's dense split and reports the step "as the combination" -
  unattributable by design, in the campaign's most expensive measurement.
  **One variable per K0 run; everything else is an in-process A/B under K1.**
- **(f) Effect smaller than resolution.** Round 35 closed itself on this
  correctly and that is the best reasoning in the record. Make it a rule: **no
  round runs whose predicted effect is below 3x the instrument's resolution** -
  which is also the strongest argument for K1.
- **(g) The structural failure.** Forty-eight rounds optimised a rate without
  computing its denominator. One GGUF header parse, no device time, no lease,
  bounds the KPI at 4.10 tok/s with the current kernels, shows 58% of the bytes
  were never instrumented, shows the target is 19% above the reference's own
  achieved bandwidth, and refutes two recorded root causes by arithmetic.
  **Rule: before any campaign round, compute the physical budget of the KPI's
  unit - bytes per token, FLOPs per token, round trips per token - and record
  it. A rate with no denominator cannot be reasoned about, and that is where
  the last nine net-negative rounds went.**

## 7. One line of housekeeping

`kpi_decode_tps.py`'s docstring says "1019-token prose fixture" while the prompt
it builds is 1,135 tokens, as the records elsewhere state. The comment is what
is wrong, not the protocol. Not edited here: another session holds the device
and the file is the live reader.
