# Round 63 is recorded twice, and what the second record holds

Written 2026-12-15, after both records were committed.

## The process failure, named

Round 63 was measured once and recorded twice:

- `cf2b987` - "round 63 record - 0.963, the tier budget was never enforced"
- `2f002aa` - "round 63 record - the budget was never enforced, and every kernel
  inflates with run position"

Both attempts are in `sim.json` (`grep -c '"round": 63'` = 2) and neither
clobbers the other. Two drivers were running the same campaign: one from an
opencode agent (it launched round 64's reader, parent pid 49275 =
`opencode-pty daemon`) and one Claude Code session. This is the second time the
campaign has double-recorded a round; round 33 was the first.

The measurement is not in doubt - both records read the same three steps from
the same log, 9,295.48 / 752.06 / 1,038.07, median 1,038.07, KPI 0.963.

## What only the second record holds

`cf2b987` has the better root cause: `pin_materialise` gates eviction on
`prefill_budget > 0`, so with the prefill off the loop body never runs and the
capacity check went out with the eviction policy. It also has host evidence the
other record lacks - 15 MB of free pages and 9.4 GB in the compressor during
run 3 - and the correct observation that the expert buffer carries 24 kernels,
not the 8 matvecs the offline bench times.

Four things are in `2f002aa` and not in `cf2b987`:

**1. The inflation is not a uniform ratio.** `cf2b987` reads run 2 -> run 3 as
"a UNIFORM 1.3-1.5x factor on every row ... machine state, not data placement".
The direction is right and the shape is not. The ratios are ANTI-correlated
with bytes read, and the deltas are not:

| kernel | run 2 | run 3 | ratio | delta |
|---|---|---|---|---|
| sigmoid_mul (reads almost nothing) | 0.193 | 0.314 | 1.63 | +0.121 |
| conv_taps_dynamic | 0.202 | 0.348 | 1.72 | +0.146 |
| expert encoder (~80 MB a buffer) | 4.259 | 5.020 | 1.18 | +0.761 |

Eight light kernels - conv_taps, mix_weights, rms, mix_apply, scale_clip_rows,
vnorm_heads, sigmoid_mul, conv_taps_dynamic - share a near-constant
**+0.1194 ms a buffer** (min +0.089, max +0.146). Over 980 buffers that is
**+117.0 ms a token, 58% of the +201.6 ms** by which the wait a token grew
(603.9 -> 805.5). The rest is size-proportional. So the degradation has two
components, and the larger one is a fixed cost per command buffer, not shared
bandwidth: a bandwidth consumer cannot add 0.121 ms to a kernel whose entire
cost is the round trip. The host side moved with it - activations 32.0 -> 40.7
us a call, readback 3.78 -> 4.59 - which a weight-bandwidth account also does
not reach.

**2. The offline bench and the live engine agree for the first time.** Run 2's
`sigmoid_mul` at 0.193 ms a buffer matches round 53's offline empty command
buffer, 0.1881 ms, to **2.6%**. In run 2 the light kernels sit AT that floor;
in run 3 the same kernel is 1.67x it. Every earlier comparison between the
bench and the engine disagreed by 3-8x; this one does not, because it compares
the one thing both measure the same way.

**3. Round 62's conclusion rests on a confound.** Round 62 read "+12.0 s of
untouched memory-bound rows" as the price its batching paid, and concluded the
commit thread was exhausted at <= 40 ms a token. Round 63 run 3 reproduces
round 62's rows almost exactly - expert 30.8/30.2, q6x8 18.5/18.0, router
8.9/8.8, conv 7.9/8.0, attn 9.4/9.2, mix_weights 5.6/5.6, mix_apply 4.0/4.1,
sigmoid 1.9/1.9 - while run 2 of the SAME configuration sits near round 60's.
The +12.0 s is run position. Round 62's own measured saving was -8.6 s over 306
removed buffers = **0.219 ms a buffer**, and the 980 that remain are worth up
to **194 ms a token** at that figure. The commit thread is not exhausted; it is
the largest un-refuted lever the campaign has.

**4. A request with nothing to prefill still prefills for 27 minutes.** Every
request in round 63 whose KV reported `reusable=100.0% would_prefill=0` still
spent 1,074-1,604 s in prefill, because the layer-major expert pass re-runs:
13,719 slices, 137.5 GB bound, 137.5/1603.7 = **0.0857 GB/s**, the USB volume's
recorded GPU-fault rate. The decode's own misses are what fill the tier - run 1
took 7,075 misses at about 10 MB each and the tier went 3.8 -> 74.0 GB - so the
pass's reads are not what the tier needs. It costs about 27 minutes a request,
three times a round, and never enters `step(engine)`. Guarding it on
`would_prefill > 0` would cut a round's wall clock from about 2 hours to about
15 minutes, which is a multiplier on every round after it.

## Device

Round 64 is the opencode driver's: it holds the ultrahub slot to
2026-12-15T15:41:54Z and started `ds4-server` pid 3902 at 11:41. This session
took no device round after 11:39:43Z and will not until the slot is observed
free.

## Correction to finding 4, from the source (2026-12-15, AST-queried)

Finding 4 above said a guard on `would_prefill > 0` would cut a round's wall
clock from about 2 hours to about 15 minutes. **That is wrong, and the reason
matters.** There is no guard to restore, because there is no prompt KV reuse in
the inkling2 serving path at all:

- `observe_prompt_prefix` (`crates/ds4_server/src/gen.rs:120-171`) is pure
  observation. It hashes the prompt, compares it to a `static PREV`, prints
  `would_prefill`, stores the prompt and returns. It takes no decision and is
  consulted by nothing. Its own name says so.
- `generate_inkling2` (`gen.rs:1509-1760`) constructs a **fresh session per
  request** at line 1548, `let mut session = Inkling2DecodeSession::new(runner)`,
  then calls `session.prefill(&prompt)` at 1550 with the whole prompt.
- `prefill` (`inkling2_session.rs:1904-1906`) forwards to `prefill_batched`
  (`1914-2270`), which rebuilds every KV cache, convolution history and block
  snapshot from `pos = 0`. There is no resume path and no check of existing
  state.

So `reusable=100.0% would_prefill=0` reports an **opportunity that exists and is
not taken**, not a decision the engine ignored. The cost figure is unchanged -
1,074-1,604 s a request, 13,719 slices, 137.5 GB at 0.0857 GB/s, three times a
round, never inside `step(engine)` - but the fix is a feature, not a one-line
guard, and anyone who reads finding 4 as cheap will be surprised.

**The precedent is in the same file.** `generate_ds41` already does prefix
reuse: a `V41_PREFIX_CACHE`, `session.snapshot(&prompt)`, `session.position()`,
and resumption with `session.prefill(&prompt[start..content_len])` and
`session.prefill(&prompt[start..])` (`gen.rs:781-825`). The machinery is
written; inkling2 simply does not use it.

**What porting it costs.** `Inkling2DecodeSession` has none of
`position`, `snapshot`, `restore` or `adopt` - checked by AST query over
`inkling2_session.rs`, all four absent. The session holds per-layer KV caches,
four convolution histories and per-block snapshots, so a snapshot API has to
capture all of them. That is the real work, and it is worth stating as a size
before anyone starts it.

An intermediate that needs no snapshot API: retain the session across requests
and skip prefill when the prompt is an exact repeat of the one the session was
built for - which is what the frozen protocol's three measured runs send. The
obstacle is that decode has already advanced the caches to position 1,263, so
reuse needs a rollback to 1,135, which is the snapshot API again unless the
state arrays can simply be truncated. Whether they can is the one thing left to
check, and it decides whether this is an afternoon or a week.

## The one thing left to check, checked: it is an afternoon

`Inkling2DecodeSession` holds `states: Vec<SessionState>` and a `pos: usize`
field (`inkling2_session.rs:228-281`); `SessionState` (61-68) holds exactly six
`Vec<Vec<f32>>` - `k`, `v`, `k_hist`, `v_hist`, `a_hist`, `f_hist`. No GPU
handles, no block snapshots. They split two ways:

- **`k` and `v` are append-only.** `st.k.push` / `st.v.push` at 2030-2031 with no
  `remove` anywhere; the sliding window is applied as a READ bound,
  `kmin = pos.saturating_sub(window - 1)` at 2033-2034. A rollback to position N
  is therefore exactly `truncate(N)`, which is the whole of the expensive-looking
  part.
- **The four `*_hist` are rolling windows of `kk - 1`**, trimmed with
  `remove(0)` (k_hist 2004-2007, v_hist 2008-2011, a_hist 2048-2051, f_hist
  2248-2251, and again on the decode path at 2359-2362, 2413-2416). Truncation
  cannot recover them - the entries for the positions being rolled back to were
  already dropped - so these must be CLONED at the boundary. At `kk - 1` rows a
  layer they are the small part.

Per-block snapshots need nothing: `blocks` is rebuilt per step from `inp_sa`
inside the layer loop (2054) and from a LOCAL `snaps` in `prefill_batched`, so
no block state persists on the session at all.

So the rollback that prefix reuse needs is: `truncate(N)` on `k` and `v` for 48
layers, a clone of four `(kk-1)`-row windows a layer taken at N, `pos = N`, and
`last_logits`. That is an afternoon, not a week, and the per-request 1,074-1,604 s
is what it buys back - three times a round, every round.

One thing it does NOT buy: the KPI. `step(engine)` is per decode token and
excludes prefill, so this is iteration rate, not score. It should be taken for
that reason and recorded as a no-effect on the KPI if it lands.
