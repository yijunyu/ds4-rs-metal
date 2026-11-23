# Handoff: DeepSeek-V4.1-Flash Coder decode campaign

Date: 2026-11-12. Repo: `/Users/yijun/ds4-rs-metal`, branch `v41-flash`.
Contract: `flashrsi/campaign.json`. Round history: `flashrsi/history.jsonl`.
State the Herdr pane renders: `flashrsi/STATE.json`.

## Objective

Raise warm single-slot decode from 6.031 tok/s to llama.cpp's **24.8 tok/s** on
the six-shard GSQ-RCO Coder export at 256K, byte-identical, and measure the
four-slot end-to-end serving rate against the reference's 17.5.

**Current accepted state**

| KPI | value | evidence |
|---|---|---|
| single-slot decode | **7.331 tok/s, 136.41 ms/step** | three fast-phase samples: 7.331 / 7.234 / 7.306 |
| four-slot serving | **6.946 tok/s over 73.7 s** | three byte-identical batches |
| gate | byte-identical | `b3d28506…` on the pinned fixture |

+21.6 % single-slot from 6.031; four-slot is 10.5x the 0.664 no-reuse figure.
24.8 is NOT reached; the gap is 3.4x and needs kernel parity, not a knob.

## Reproduce

```bash
cargo build --release -p ds4_server --features metal

python3 bench/v41_coder_round.py --probe        # 3.5 min: phase (fast if prefill <150 s)
python3 bench/v41_coder_round.py --dry-run      # pinned single-slot round, no ledger write
python3 bench/v41_coder_round.py               # writes if faster than the stored best
python3 bench/v41_coder_round.py --ab DS4_V41_EXPERT_CACHE=72   # paired A/B in ONE invocation

DS4_V41_PREFIX_CACHE=1 python3 bench/v41_slots.py --json   # four-slot, writes if faster
python3 bench/v41_prefix_selftest.py            # repeat/extend/different, cache off vs on
python3 bench/v41_prefix_selftest.py --slots    # two four-slot batches must agree
python3 bench/v41_census_check.py               # served structure vs baseline (146 cbs, 2447 disps)
python3 bench/v41_kernel_census.py              # per-kernel counts vs baseline (36 kernels, 2440 disps)
```

Protocol: 1019-token prompt, 128 generated, ctx 262144, one warm-up + 3 runs,
warm memcpy slab, `DS4_V41_SLAB_PREAD=0`, **96-slot expert cache** (owner
amendment 2026-11-12), model `/Volumes/Data/coder/IQ2_XXS`.

## Measurement rules learned the hard way

- **The phase moves on the scale of minutes.** A fast probe (142 s) does not
  imply a fast round: one round saw prefill 175 -> 190 s after a 158.9 s probe.
  Do not re-sample the KPI without two consecutive probes under 150 s.
- `coder_kpi` and `cluster_kpi` store the BEST measured; both readers refuse to
  overwrite a better figure unless `--accept`. That guard caught three attempts
  that were slower only because the machine had slowed.
- For any comparison, use `--ab` (both arms in one invocation) rather than two
  separate rounds; the phase cancels.
- A kernel change is gated by the byte-identical fixture AND the kernel census;
  a timing claim additionally needs a fast phase or an A/B.
- A reference `llama-server` on `:8017` is restarted by something outside this
  session within ~30 s; its old instance warmed this model's pages, so killing it
  makes rounds colder. Do not fight the restarter.

## What landed

1. **llama.cpp's q5_K algebra** (`ds4_laguna_q5_K_matvec_fast_f32`, `..._r_f32`
   with the BF16 round fused into the epilogue): min term hoisted to
   `dmin*sm*sum(y)`, scale after the `q*y` sum. Dispatches 2689 -> 2447.
2. **The same algebra on every plain Q5_K matvec** (`encode_matmul_qk`) and **one
   dispatch for the eight grouped attention-output matvecs**.
3. **Cross-request KV prefix reuse** (`DS4_V41_PREFIX_CACHE=1`): `V41State`
   clone + engram replay + **device ring snapshot/restore**
   (`tests/v41_prefix_rings.rs`); template-aware split makes `A` reusable by
   `A + tail` (218 s -> 8.4 s).
4. **Instruments**: `--probe`, `--ab`, served census (`DS4_V41_CB_CENSUS=1`) with
   per-site GPU/wall/encode/drain, kernel census, prefix selftest, strict
   no-regression guards, and the server now prints the full model-load error
   chain (`{e:#}`) instead of dropping the cause.

## What is actually left

- **Kernel parity is the only lever.** `routed_moe` is 31 ms of GPU at ~80 GB/s
  effective and `attn_out_chain` 26 ms, against 78 ms GPU busy and ~30 ms encode
  per 159 ms step. llama.cpp's stack is the reference.
- **The IQ2_XXS sum6 is implemented and priced, and it lost.** Our
  `ds4_kernel_mul_mv_id_iq2_xxs_sum6_f32` (in `handwritten_v41/v41_ext.metal`,
  git `27fdf09`) is byte-identical but **11.7 % slower** than antirez's
  (166.47 vs 149.06 ms in a paired A/B). It is UNWIRED. A gain needs different
  arithmetic or tiling, not a translation. Its first attempt failed to compile
  because of an address-space cast (`threadgroup` pointer cast to `device`);
  both the cast and the error-chain diagnostic are fixed in `eb74538`.
- **Merging submissions is rejected**: project+attention+output+router in one
  buffer measured 182.16 ms against 138.45 with it off. A longer buffer delays
  the GPU start by more than the saved commits.
- **Fewer waits is neutral**: removing the project wait on 32 layers measured
  160.17 vs 160.11.
- **The MoE slot map is rejected by measurement**: the expert cache hits 90 %
  (216 hits / 24 misses, 0.199 GiB slab), so host-computed misses would trade
  ~10 ms of copy for ~20 ms of CPU matvec; the all-CPU path is 0.362 tok/s.
- **B-way decode** (`docs/V41_NTOKEN_SCOPE.md`) is a kernel refactor that helps
  four-slot concurrency, not the single-slot KPI.
- **Ascend**: the harness is already mirrored in `crates/ds4_ascend`, but V4.1
  kernels exist only in `mlir_to_msl.rs`; `mlir_to_pto.rs` has zero laguna/dsv41/
  engram/hc emitters, and `ds4_ascend` implements DS4-Flash. See
  `docs/ASCEND_V41_GAP.md`.

## Added 2026-11-18: what rows 141-159 established

These were measured after the handoff above was written, mostly by working the
live census without reading this file first -- which cost three rows re-deriving
a lever listed under "Do not repeat". Recorded here so that does not recur.

**The step's shape has not changed.** 306 command buffers, 2,447 dispatches,
GPU busy 77 ms, encode 65-102 ms, drain 88 ms. Drain splits **exactly 50/50**:
44.2 ms submit/queue (pre) and 44.2 ms delivery (post).

**Host readbacks are 80 a step, not 40** (rows 141-143 reasoned from the router's
40 alone). `RoutedMoeBuffers::read_back` copies SIX buffers a layer and had never
been charged to any counter: pair gate and up, sum6 mid, projected out, tail
block and residual, shared expert. So 40 router readbacks of 816 B and 40 MoE
readbacks of 302 KB, 12.40 MB a step in 1.13 ms of copy. **The copy is free in
both populations; the barrier is the cost.** A third reader
(`AttnAfterBuffers::read`) exists and is dormant on the served chained arm.

**Per-dispatch cost spans 21.6x, so a single figure is meaningless** (row 158,
`tests/v41_dispatch_price.rs`, doubling arm with `double_bound()` asserted):

| kernel | dispatches | us/dispatch |
|---|---|---|
| `laguna_q5_K_matvec_fast` | 242 | **88.67** (three runs: 88.67 / 88.64 / 88.91) |
| `hc_expand4` | 47 | 12-15 |
| `bf16_linear` | 509 | **4.10** (3.80 / 4.10 / 4.26) |

Ranked by count the BF16 round is the biggest kernel in the step and costs **3%**
of the GPU; the matvecs are under half its count and own **28%**. `DS4_V41_DOUBLE_KERNEL`
is the instrument and it needed a `double_forced` latch -- the third field to need
one, after `no_wait` and `bf16_skip` -- because `reset_cost` re-read the
environment at every token and wiped the arm before a dispatch was encoded.

**`routed_moe`'s "copied" column is the SHARED EXPERT, not routed copies** (row
148). The routed path never calls `weight_buffer`, which is the only thing that
charges `by_site_bytes`, so the 973.21 MB in that column is three Q5_K shared
expert tensors over 40 layers, to the byte. Routed copies (948.79 MB) appear in
no census column. The printed "53% reused" divides two unrelated populations and
is meaningless; the real figure is 54%.

**The routed MoE kernels alone run at 94 GB/s** on real IQ2_XXS (row 144/156,
stable at two expert-cache settings) against the ~297 GB/s that the three dense
sites reach. The format is the limit, not the wrapper. `routed_moe`'s site time
is a blend: 2 of its 11 dispatches a layer are the MoE pair/sum6 and 9 are the
shared expert and the fold.

**Batching four tokens is slower, at every cache size it can use** (rows 155).
1.20-1.24x at 48 slots, **1.11x at 24** -- which is its floor, because four
tokens x six experts is 24 distinct and the cache refuses below that. Below the
floor the batched arm silently drops to the slab path and the comparison is
invalid. Row 153's "1.9x faster" was two runners each holding a 72-slot cache
(41.5 GiB) on a host already holding 46 GB; retracted in row 154.

**Selective wait-deferral is built and does NOT pass bit-identity** (row 152).
`set_defer_waits(true)` with per-site masking and drains at all three readers
completes without aborting and changes all 129,280 logits, for all eleven sites
tried including a two-command-buffer one. Cause unidentified; `defer_waits`
defaults false and no environment variable enables it. It is moot as a lever
regardless: this handoff already records that removing 32 project waits measured
160.17 vs 160.11 ms, so 226 waits are about **0.42 ms**, not the 65 ms row 151
sized from a 0.29 ms average.

## Gate relaxed by the owner (2026-11-22)

The campaign gate is now **"the served output text is byte-identical"**, not
"every kernel bit matches upstream". A kernel rewrite may change rounding if the
served text does not move. Instrument: `bench/v41_text_gate.py KEY=VALUE`
compares base against the override in two served runs. The default is a SCREEN
(the first 600 chars of the fixture, 64 tokens); `--full` is the pinned 1019-token,
128-token protocol, which a candidate must also pass before it serves or banks a
KPI. First run: `DS4_V41_FUSED_ROPE=0` -> IDENTICAL (sha 230c790882620eb3), 24
minutes on the busy box (two server loads and prefills). That run is a positive
control only: no override has yet been shown to make the screen report DIFFERS,
so its sensitivity is unproven.

### Text-gate sensitivity (row 195, 2026-11-22)

- `bench/v41_text_gate.py DS4_V41_MAX_TOKENS=63` reports DIFFERS (exit 1). The instrument works.
- `DS4_V41_BF16_SKIP=1` (deletes every bf16 round; logits change, row 149) is IDENTICAL on the 64-token screen. The screen does not detect rounding-scale changes. Treat a screen pass as "no gross error" only; `--full` is still required before banking.
- `--full` cannot finish on m1u while :8017 is resident: the 1019-token prefill took 1188.7 s against the bench's 1200 s HTTP timeout. Raise the timeout in `bench/v41_served_bench.py` or run it on a quiet box.

### Full text gate (row 196, 2026-11-23)

`v41_text_gate.py --full DS4_V41_BF16_SKIP=1` is IDENTICAL (sha b3d28506bea89b19). It ran in the approved :8017 stop window, under heavy memory pressure (prefill 652 s base, 2331 s override). The full protocol (1019-token prompt, 128 tokens) does not catch the removal of the BF16 rounding programme, even though row 149 shows the logits change. The text gate, at both lengths, filters gross errors only. A stricter gate would need more prompts, longer output, or a logit-margin check.

## Design documents

`docs/DS4_V41_FLASH.md` (round log), `docs/V41_DATAFLOW_PLAN.md` (its central
hypothesis was falsified by the merge A/B), `docs/MOE_HYBRID_PLAN.md`,
`docs/V41_NTOKEN_SCOPE.md`, `docs/V41_PREFIX_REUSE_PLAN.md`,
`docs/ASCEND_V41_GAP.md`.

## Do not repeat

no-wait mix/project (243 ms; per-wait removal is neutral), LFU/ClassLRU/CRF
expert policies, plan-protected LRU, the fused BF16 round inside the OLD naive
matvec (178.74 ms; the epilogue on the FAST kernel is fine), expert prefetch,
caller-owned pair/sum6 split, routed NR0=8 (wrong output), NSG=4 or NR0=1/4 on
the fast kernel (noise or worse), 96-vs-72 comparisons in a slow phase
(indistinguishable), a straight port of antirez's IQ2_XXS sum6 (correct but
11.7 % slower), and any absolute claim taken without a phase probe.
Additions from rows 141-159 (2026-11-18):

- **A per-unit average is not a marginal cost.** Row 143 divided drain by command
  buffers (0.29 ms a wait); row 151 multiplied it by 226 and got 65 ms against a
  recorded **0.42 ms**. Row 158 found the same substitution on dispatches -- a
  31 us average over 4.1 us for the BF16 round and 88.7 us for the matvec. Use
  `--ab` or the doubling arm, never a quotient of totals.
- **Selective wait-deferral** -- built, fails bit-identity for every site tried,
  and per-wait removal is neutral anyway.
- **Shrinking the expert cache to make batching win** -- 24 slots is the floor for
  four tokens and the batched walk is 1.11x slower there.
- **Moving where a term is computed, expecting the same bits** (row 189): fast-math
  contraction makes the expression's shape part of the result. The sum6 tail
  rebalance changed 84 of 5120 lanes and lost 15-32%.
- **Assuming dead code is inert under fast-math** (row 194): a function-constant
  branch that never runs moved 4531 of 8192 q5_K output bits.
- **uint2 type-punned byte loads in the fast q5_K kernel** (row 194): 1.3-1.9x slower.
- **A ratio measured once.** Re-run it at a second setting of a parameter that
  should only cost memory. See `docs/V41_MEASUREMENT_DISCIPLINE.md`.

## Added 2026-11-20: the 15 % occupancy datum has no mechanism, by arithmetic

Row 161's follow-up says the hypothesis left is occupancy, and points at the
kernel's own comment: "NSG=4/NR0=2 was ~15 % faster and produced the WRONG BYTES."
Two things can be settled from the code without a run.

**The rows per threadgroup are unchanged by that swap.** The host sizes the grid
from `rows_per_group = ROUTED_NR0 * ROUTED_NSG` (`v41_bridge.rs:10734`), so
(NSG=2, NR0=4) and (NSG=4, NR0=2) both cover **8 rows per threadgroup** and dispatch
the same number of threadgroups. The codebook load and the barrier are paid once
per *threadgroup* (`v41_ext.metal:584-590`), so the fixed cost per row is identical.
The only thing that changes is the split inside the threadgroup -- 2 simdgroups x 4
rows becomes 4 x 2 -- and the thread count (64 -> 128). That is a different
experiment from "each threadgroup pays its fixed cost to cover barely 2.5 blocks",
and it cannot deliver the saving that sentence describes.

**The 15 % figure is half the work, not a speedup.** With `ROUTED_NSG = 2` still on
the host, grid.x was sized for 8 rows per group while the kernel declared NSG=4 and
`sgitg` never left {0,1}: `first_row = (tgpig.x*4 + {0,1})*2` covers rows 0..3 of
each 8-row group, so rows 4..7 were never computed -- **half the output rows**.
That is why the bytes were wrong, and it also means the run did half the work. A
15 % step for half the rows is *worse* per row than the current kernel, so the
number points away from the change, not toward it. It must not be quoted as a
direction or as an order of magnitude.

**What would have a mechanism** is raising `NR0 * NSG`, which is the only way to
reduce the number of threadgroups and therefore the number of codebook loads and
barriers per row. (NSG=2, NR0=8) or (NSG=4, NR0=4) puts 16 rows in a threadgroup.
It needs three code changes before any measurement: the `sumg[NR0]`/`sumu[NR0]`
arrays and their initialisers, the row loop bound, and the two threadgroup-array
load indices, which are currently sized for NSG=2 (`svalues[256]` at
`32*NSG*4` entries, `ssigns[128]` at `32*NSG*2`) and would overrun at NSG=4 --
guard the load rather than growing the table. Then the byte-identity gate
(`crates/ds4_metal/tests/v41_slots6_pair_gate.rs`) and an interleaved arm, as
always. Nothing here is measured; it is what the code says, and it is recorded so
the next session does not spend a row re-deriving it.

**Measured 2026-11-20: that shape loses.** `NR0` is now Metal function constant
601 in our slots6 pair, so 4 rows a simdgroup and 8 rows are built by ONE binary
and interleaved A/B/B/A in one process (`tests/v41_slots6_occupancy.rs`,
`DS4_BENCH_SLOTS6_OCC=1`, `set_slots6_pair_nr0`). At a real IQ2_XXS layer of the
Coder export the arms are byte-identical -- **0 of 13,824 mid logits and 0 of
5,120 out values differ** -- and the GPU is **1.089x / 1.091x SLOWER** at 8 rows
(0.4996 -> 0.5443 ms a call; wall 1.019x / 1.038x). Halving the threadgroups does
halve the codebook loads and barriers per row, but 8 rows inside each simdgroup
lengthen the serial chain, and that costs more than the fixed cost saves. The
served default stays `NR0=4`, and the whole-step gate re-read 0 of 129,280
differing at 0.991x. The one shape this left untested was `(NSG=4, NR0=4)`.

**Both 16-row shapes measured 2026-11-21, and both lose.** NSG is now function
constant 600 too, the loads are bounded at 256/128, and the same instrument runs
a rotation of all three geometries in one process (`set_slots6_pair_nsg`). Byte
identity holds in both arms (0 of 13,824 mid, 0 of 5,120 out). GPU: control
0.5022 ms, `(4,4)` **1.029x / 1.026x SLOWER**, `(8,2)` **1.096x / 1.091x
SLOWER**; wall 0.997-1.019x and 1.012-1.041x. Removing the serial-chain penalty
cuts the long arm's damage from 9% to under 3%, but the wide arm still loses:
the threadgroup-level saving is real and smaller than the cost of the extra
warp. **Occupancy is closed in every distribution at 16 rows.** The next lever
is the dequant arithmetic itself, not the grid.

**The "94 GB/s" the campaign has carried is a site blend, not a kernel rate
(2026-11-21).** Pricing the two routed kernels individually by doubling them at
runtime, in one process, on layer 10: **pair +0.2888 ms for 36.50 MB = 126.4
GB/s; sum6 +0.1809 ms for 23.22 MB = 128.4 GB/s** (second run 127.1 / 130.1).
Rotating through twelve different six-expert sets changes nothing -- 0.4969 ms
cold against 0.5003 ms warm, 0.993x -- so that is not a cache artefact of the
harness, and both kernels are **compute-bound on the dequant**: this machine's
dense sites reach ~297 GB/s, so memory is not the limit. `routed_moe`'s site time
covers 11 dispatches a layer, and row 148 established 9 of them are the shared
expert and the fold; dividing the SITE time by the ROUTED bytes was never the
kernels' rate. Both formats -- IQ2_XXS 66 B blocks and Q2_K 84 B blocks -- land
at the same ~127 GB/s, so the deficit is per-weight arithmetic, not block size
or one bad kernel. Instrument: `tests/v41_slots6_kernel_split.rs`,
`DS4_BENCH_SLOTS6_SPLIT=1`.

**The pair is 53% dequant arithmetic, and its load path already runs at 266 GB/s
(2026-11-21).** A load-only arm of our slots6 pair (function constant 602) reads
every global byte the full kernel reads and skips the codebook gathers, sign
selects and dots. Priced by doubling: **pair full 0.2922 ms (124.9 GB/s),
load-only 0.1373 ms (265.9 GB/s), arithmetic share 53.0%**. Against the ~297 GB/s
the dense sites reach, the bytes are nearly free; the whole remaining deficit is
per-weight dequant. Removing all of it would save 0.155 ms a layer. The Q5_K
family measured the same shape at ~60% / ~255 GB/s, so this is the cost of 2-bit
block dequant, not an IQ2_XXS quirk. The sum6 is still unsplit. Instrument:
`tests/v41_slots6_loadonly.rs`, `DS4_BENCH_SLOTS6_LOADONLY=1`.

**That arithmetic is 94.6% the four dots, and a dot is already minimal
(2026-11-21).** A no-dot mode (constant 603) keeps the gathers and sign selects
and replaces the dots with minimal consumption: **full 0.2946, no-dot 0.1445,
load-only 0.1359 ms**; arithmetic 0.1587 = dots 0.1501 (94.6%) + gather/select
0.0086 (5.4%). A float4 dot is 4 multiplies + 3 adds; changing their order or
type changes the bits, and byte identity is the gate. **So the pair has no
remaining lever under the gate except the byte format, which is the model's.**
The first no-dot version summed all four lanes and measured SLOWER than the full
kernel (0.359 vs 0.281) -- replacing dots with comparable adds removes nothing.

**Both served routed kernels are now ours and at parity (2026-11-22).** The
slots6 `q2_K` **sum6** is written as upstream's body term for term with the
expert base from the bound pointer: **bit-identical, 0 of 5120 out values**, and
**floor 0.1812 ms his against 0.1805 ours** (128 GB/s, unchanged). The first
draft differed in 189 of 5120 lanes because `nb11`/`nb12`/`nb1` are BYTE strides
being added to a `float *` -- the offset scaled by 4, and experts 1..5 read the
wrong address. Keep a `char *` base, as upstream does. Both halves are now
editable; the sum6's own load/arithmetic split is the next measurement.
Gate: `tests/v41_slots6_sum6_gate.rs`, `DS4_BENCH_SLOTS6_SUM6=1`.

**The sum6 is the denser arithmetic target (2026-11-22).** Splitting it the same
way (constant 604): **full 0.1813 ms (128.1 GB/s), load-only 0.0507 ms (458.4
GB/s) -- 72.1% arithmetic**; at 20 rounds 0.245 / 75.5% at 520.4 GB/s. The pair
by contrast is 53.0% arithmetic with a 265.9 GB/s load path. So the *smaller*
routed half (23.22 MB against 36.50) spends nearly three quarters of its time in
the Q2_K 32-bit unpack, and per byte it is the more arithmetic-bound of the two.

## Added 2026-11-22 (rows 163-170): the routed MoE is priced end to end

Both served routed kernels now have an ours implementation, are wired through the
source switch, and are **priced**:

| finding | number | row |
|---|---|---|
| 16 rows a threadgroup, both shapes | bit-identical, **1.03x / 1.09x SLOWER** | 163, 164 |
| pair rate (was quoted as 94 GB/s) | **126 GB/s**, a site blend was being read as a kernel rate | 165 |
| pair arithmetic share | **53.0%**, load path 265.9 GB/s | 166 |
| of that arithmetic, the dots | **94.6%** -- a float4 dot is already minimal, bit identity closes it | 167 |
| slots6 sum6 written | **0 of 5,120** out values differ; 0.1812 his against 0.1805 ours | 168 |
| sum6 arithmetic share | **72-75%**, load path 458-520 GB/s -- denser than the pair | 169 |
| served provenance | recorded and asserted both ways; 74 last-bit lanes localised to the pair | 170 |

**What is closed, and what is left.** Closed under the byte-identity gate: the
grid (both 16-row shapes), the pair's arithmetic (94.6% dots, minimal), and the
sum6's arithmetic share (measured, not yet attacked). Left: the sum6's inner
loop has never had a rewrite attempted, and the Q2_K unpack is now the denser
target at 72-75% arithmetic against the pair's 53%. The KPI is still
unmeasurable on this box (round 3: prefill 1109.7 s and 978.35 s against a 150 s
bar, with the reference engine resident at 70.6 GB).

**The sum6's arithmetic is also itemised (2026-11-22, row 171).** A no-fold
diagnostic (constant 605) keeps all 32 masked multiply-adds and drops the scale
fold: the fold is **21-24% of the arithmetic**, so the multiply-accumulates are
76-79%. Both routed halves' arithmetic are therefore minimal under the gate --
the pair's dots (94.6%) and the sum6's MACs (~77%) -- and only ~22% of the
sum6's arithmetic is even a candidate.

**The top site's "~60% dequant arithmetic" was 24% (2026-11-22, row 172).** The
q5_K matvec load-only ablation, re-run three times at both microbench shapes:
4096x8192 share **25.5 / 23.9 / 24.5%**, 4096x1024 **2.5 / 6.0 / 2.6%**. The
60% came from a quotient of totals (0.525 ms real against 0.389 ms per command
buffer), the substitution rows 143/151 already outlaw. So the top site is ~75%
loads at 45 GB/s against the dense sites' ~297, and **`kernel parity on the top
sites` closes as measured**: the deficit is the load path and the format, not
arithmetic.

**The q5_K microbench prints LATENCY, not throughput (2026-11-22, row 173).** Its
`price()` blocks per dispatch; hoisting that wait raises 4096x8192 from
**46-48 GB/s to 87-98 GB/s** over five runs, so the wait is **46-52% of every
figure the file prints**. Row 172's 24% arithmetic share is a ratio through the
same wait and stands; the absolute 45 GB/s does not -- the served path batches,
so the kernel is ~2x faster in production than that file has been saying.

**The top site's 3.3x gap is not cache (2026-11-22, row 174).** Reading a
different 1.4 MB slice each dispatch instead of re-reading one: **cold/hot 1.002
/ 1.008 / 1.017**. With arithmetic excluded (24%), the harness wait excluded
(46-52%), and cache excluded, the remaining suspect is the **access pattern** --
q5_K's 176-byte blocks with a per-lane stride against the dense sites'
contiguous reads. That is a hypothesis for the next round, not a result.

**The routed site's nine cheap dispatches (2026-11-22, row 176).** The shared
expert -- 9 of `routed_moe`'s 11 dispatches a layer (row 148) -- reads 29.03 MB at
**180 GB/s** (0.1601-0.1619 ms, three runs). So the site's majority of dispatches
is its *cheapest* work; the routed pair+sum6 are the expensive two. Any site-level
figure must say which population it means.

**The block count is not a tiling lever (2026-11-22, row 178).** On the hoisted
harness, `out_dim` held and `in_dim` 2048/4096/8192 (8/16/32 blocks a row):
**76.4 / 96.6 / 152.8 GB/s**, time 1.58x and 1.26x for 2x bytes. Sub-linear, so
the RATE RISES with work per dispatch -- per-dispatch overhead amortising, the
opposite of a per-block cost. The access-pattern hypothesis loses its cheapest
form; what is left of it is the per-lane stride WITHIN a block, which needs a
kernel variant rather than a shape sweep.

**The microbench's 30 GB/s ceiling was two defects (2026-11-22, row 180).** The
same f32 kernel on the same bytes runs at **30.4 GB/s through `matmul_plain` and
279.8 hoisted -- 9.22x** -- and 279.8 reproduces the dense sites' ~297. The first
hoisted attempt read **2.3 GB/s** because `weight_buffer` copies the whole 46 MB
slice into a new device buffer for an unregistered weight, once per call. So
"the harness is the ceiling" needed two fixes, and the seam now takes a prebuilt
weight. The q5_K-versus-f32 stride comparison is possible from here.

**The access pattern is dead (2026-11-22, row 181).** On the harness rows 173/180
fixed, at matched bytes: **q5_K 205.6 GB/s against the dense f32 matvec's 211.0 --
ratio 0.974**. So the addressing costs 2.6%, and with rows 172 (arithmetic 24%),
173 (the wait), 174 (cache) and 178 (block count) every form of that hypothesis
a shape sweep can test is excluded. The dense comparison is also shape-dependent:
f32 reads 211 here, not the ~297 the campaign has quoted.

**At its own size the pair's load path BEATS a dense reader (2026-11-22, row
182).** A dense f32 reader at the pair's 36.50 MB a dispatch reads **199-201
GB/s**; the pair is **124.9 full and 265.9 load-only**. So 2 bits buys **33% more
load bandwidth** and costs **38% on the full rate** -- cheaper to read, dearer to
unpack, and the routed deficit is arithmetic alone. Any gain must make the unpack
cheaper without changing the bits, which row 167 showed is closed for a float4
dot.

**The pair's lead holds at every size (2026-11-22, row 183).** Over registered
pages -- one 830 MB anonymous mapping, windows carved by `weight_buffer`, the
served path's own mechanism -- the pair's load path reads **328 / 364 / 387 GB/s
at 207 / 415 / 830 MB** against dense's 271-333. Row 182's 33% advantage is
confirmed, not a small-shape artefact. Two instrument defects were fixed on the
way: windows indexed past the mapping, and a rate that divided by 4 where it
should have multiplied (16x, reading 20 GB/s for a 328 GB/s kernel).

**Both routed halves now have a size-swept load path (2026-11-22, row 184).**
The sum6 over registered pages: **368-372 / 388-396 / 502-508 GB/s at 82 / 165 /
330 MB**, rising 1.35-1.38x. At 330 MB it reads 502-508 where the pair reaches
387 at 830, so the sum6 is the more bandwidth-efficient half per byte. Row 169's
458 was a small-size reading and understated it ~10%; its arithmetic conclusion
(72-75%) is untouched, and whether THAT share is also size-dependent is the next
question.

**The sum6's arithmetic share FALLS with size (2026-11-22, row 185).** Timing the
full and load-only arms on the same registered windows, whole-run A/B/B/A blocks,
six runs: **~50% at 82 MB, 29-47% at 165 MB, 35-47% at 330 MB** (REPS=16: 44-51 /
29-38 / 35-36%). The full rate rises faster (159-366 GB/s) than the load path
(363-573), so at large sizes the sum6 is not arithmetic-bound. The prediction
(share rising to 75-80%, full rate flat at ~128) missed in direction on both
counts. Synthetic bytes and a wall-clock harness; the served 23 MB layer keeps
row 169's 72-75%. Also measured: with the :8017 engine stopped, probe prefill was
**311 s** against 951-1142 s with it resident -- better, still over 150 s.

**Row 185 is retracted as a curve; the served share is ~66-70% (rows 186-187).**
The wall-clock harness behind rows 184-185 (four command buffers, 1-8 ms) does
not reproduce: the same binary read the 82 MB share at 26% and 56%, and row
184's load-path rise read 0.92x today against 1.37x recorded. On GPU timestamps
(eight dispatches in one buffer) the served shape, mid 2304 x out 5120, reads
**70.2-70.7%** over six runs -- row 169's 72-75% by a second instrument. This box
is an M1 Ultra (96 MB SLC, ~800 GB/s DRAM); 82 MB load-only readings of 823-898
GB/s were cache. With each dispatch reading its own windows (186 MB a run) the
served share is **66.5-66.8%** over five runs, so the cache explained 4 points and
the sum6 at served size is two-thirds arithmetic. Only the 330 MB end of row 185
(~40%) holds. Predictions: round 24 1 of 2, round 25 0 of 2.

**The served sum6 pays for 12 blocks a row while carrying 9 (row 188).** Its
lanes split a row's blocks four ways, and mid 2304 is 9 blocks (3/2/2/2). Cold,
in one GPU clock state, t(2304) is 0.94-0.96x t(3072) and 1.23-1.38x t(2048).
Balanced, it would save ~19% of the kernel, ~1.2 ms a step. A bit-identical route
exists: the three idle groups compute block 8's per-row contributions (rows
2/1/1) and shuffle them to the ix=0 lanes, which add them where they always did.
**Built and REJECTED in row 189**: 84 of 5120 lanes differ from upstream (a
term computed then shuffled cannot be contracted into the accumulator the way
the one-expression body can under fast-math) and it is 15-32% SLOWER. Patch kept
at `benchmarks/v41/rejected/row189_sum6_tail_balance.patch`. Watch the clock: ~1 ms buffers land in two GPU clock states, so
compare points within one run, in one state.

**The GPU clock state is not ours to set (row 190).** Served-shape dispatches
read ~0.158 ms (the norm, 85-100% of samples) or ~0.093-0.113 ms. Idle gaps of
0-50 ms before a buffer change nothing; 2 s of back-to-back load never ramps;
a fast episode appeared once, unprompted, for ~0.25 s. So it is not a decode
lever, and every GPU time on this box can move 1.4-1.7x with no local cause --
compare only within one run and one window.

**The top site is limited by the matvec frame, not by q5_K (row 191).** Cold,
on GPU timestamps, eight windows a buffer: the served q5_K fast matvec reads
**275.5-276.2 GB/s at 4096x8192** (0.0836 ms -- the served census's 88.67 us) and
271.6 at 8192x5120, i.e. **0.93-1.20x a dense f32 matvec** on the same bytes. The
sum6's cold load path reaches 437-442 and DRAM ~800, so the frame (rows per
simdgroup/threadgroup, threads in flight) is the limit. NSG/NR0 on the fast
kernel is on the do-not-repeat list from noisier instruments.

**Re-priced in row 192 and CONFIRMED.** A verbatim clone with NSG/nr0 as
constants 607/608, nine geometries, cold and GPU-timed, two runs agreeing to 1%:
every geometry is bit-identical to the served kernel, and the served (2,2) is
the fastest. One row a simdgroup loses 31-44%, and 16 rows a threadgroup lose 15-26%.
(4,2) is within +/-3% of the clone's (2,2), with the sign changing by shape. The
top site's grid is closed; what remains is the kernel's per-thread structure.

**The fast q5_K kernel's per-thread loads: two rejections (rows 193-194).** A
load-only mode (609) read 1.20-1.33x SLOWER than the full kernel, so it bounds
nothing. Fetching the 8-byte q1/q2/qh runs as uint2 into thread arrays (610) is
1.3-1.9x slower. Worse for the gate: with 610 OFF, i.e. a branch the function
constant removes, the clone differed from the served kernel in 4531 of 8192
lanes at every geometry. Under fast-math, byte identity depends on the whole
function's text. Gate every edit on the real bits, even one that "cannot" reach
the arithmetic. Diffs: `benchmarks/v41/rejected/row193_194_q5k_loadonly_vecload.patch`.

**Three instrument lessons worth carrying.** A `device` pointer array indexed by a
loop variable was the plausible cause of 189 wrong lanes and was NOT it -- byte
strides added to a `float *` were (row 168). And agreement closures must treat
NaN-in-both as agreement: the first one reported 4,931 of 5,120 lanes as failing
while the worst real error was 1.5e-5 (row 170). And a SHORT kernel body
measured in ROTATION is a pipeline-state measurement: the sum6's fold share read
0.836 and 0.249 on the same edit until each arm was held for a whole run, after
which four settings agreed to 0.032 (row 171).
