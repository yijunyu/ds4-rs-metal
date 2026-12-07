# Where prefill time actually is — measured 2026-12-06, round 34

The first measurement in this campaign taken **on the engine that serves this
model**, with an instrument that was **already in the tree** (`DS4_CHUNK_KPROF`
in `single_buffer_encoder.rs`, dumped by a `Drop` guard on every exit of
`prefill_chunk`). No code change.

| stage | wall | share | dispatches |
|---|---|---|---|
| **`4_ffn_moe`** | **277.20 s** | **96.5%** | 1330 |
| `3_output_proj` | 5.12 s | 1.8% | 129 |
| `1_attn_half` | 3.15 s | 1.1% | 430 |
| `2_attn_core` | 1.06 s | 0.4% | 211 |
| `2c_idxsetup` | 0.57 s | 0.2% | 588 |
| `2b_flash_batched` | 0.027 s | 0.0% | 21 |
| `2c_score` | 0.007 s | 0.0% | 21 |
| `0_phaseA` | 0.004 s | 0.0% | **0** |
| `2c_topk` | 0.0003 s | 0.0% | 21 |
| **total** | **287.1 s** | | **2751** |

## What this kills

- **Attention is 1.7% in total.** The "sequential attention inside a chunk"
  lever named one round earlier does not exist.
- **The indexer is 0.2%.** V4-Flash's sparse-attention selector is not a cost.
- **`0_phaseA` is 0.0% with zero dispatches**, so `DS4_CHUNK_PHASE_A_BATCH` is
  genuinely defaulted on — that source comment was accurate.
- Every lever rounds 24-33 reached for lives inside the one stage nobody had
  sized.

## What it does NOT establish

That 96.5% is reducible. A stage can be large and irreducible, and this one holds
**both** the expert reads and the expert matmuls. For a 1019-token prompt against
148.77 GB of expert tensors, part of that share is the model, not the engine.

What it does settle is **where the contested I/O question lives**: expert I/O and
expert compute are inside this single stage. That is why rounds 24-33's I/O
experiments were moving a part of 96.5% with no way to separate it from the
compute beside it — neither null nor attributable. **Separating them needs its
own instrument, not another I/O flag.**

## Two corrections this measurement forced

**The prompt is prefilled in SEGMENTS, not one chunk.** The entry lines read
`k_positions=199 start=0` and later `k_positions=1018 start=0`. My reading of the
`auto_chunk` conditions gave a single chunk of K=1018; that was incomplete,
because the caller above `prefill()` feeds the prompt in pieces. **Per-token
figures such as "315 ms a token" must be recomputed against the real
segmentation.**

**The KPI band is still unmeasured in the current regime.** 257.3 / 218.5 / 237.3
spread far wider than the ±2.2% this campaign has been using to void rounds.

---

## Final figures for the whole run, and two corrections

The table above was read mid-run. At the run's end, across **both** requests and
the 128 decode steps:

| | |
|---|---|
| cumulative total | **875.54 s** |
| dispatches | **16,236** |
| **`4_ffn_moe`** | **839.77 s = 95.9%**, 8,376 dispatches |

So the share holds at ~96% over the whole run, which means **decode is
MoE-dominated too**, not just prefill.

### Correction 1: the "prefilled in SEGMENTS" claim above was overreach

The only `entry` lines are `k_positions=199 start=0` and `k_positions=1018
start=0` — **both `start=0`**. That is two requests, each prefilling in ONE
chunk, not one prompt fed in pieces. The evidence supports "two calls of
different length" and nothing more. My reading of the `auto_chunk` conditions
(one chunk, K=1018) was right for the 1019-token request after all, and the
correction I wrote against it is withdrawn.

### Correction 2: the KPI reached its target, and that means less than it sounds

`kpi=261.2` against `target_value = 261.0`. But that target was **reset by me in
round 28**, from 324 down to the measured family mean, when I judged the campaign
device-bound. **Hitting it means performing at the baseline, not beating it.** No
speed has been produced; what the campaign has produced is knowledge, including
the correction of several of its own conclusions.

Stated plainly so a later reader does not mistake a re-based target for a win.

### And this round argues against instrument cost once more

Round 34 carried `DS4_CHUNK_KPROF=1` and returned the **best** KPI of the last
four (261.2 against 257.3 / 218.5 / 237.3). The spread is environmental.

---

# Round 35: the dominant stage is 99.4% HOST

Same instrument plus `commit_wait_gpu_us` (already in `deferred.rs`) on all four
`kprof_*` stages, so each reports wall, GPU-busy and host.

| stage | wall | share | GPU-busy | **GPU % of stage** | host |
|---|---|---|---|---|---|
| **`4_ffn_moe`** | 594.97 s | 93.3% | 3.29 s | **0.6%** | **591.68 s** |
| `3_output_proj` | 12.42 s | 1.9% | 5.94 s | **47.8%** | 6.49 s |
| `2_attn_core` | 13.74 s | 2.2% | 2.56 s | 18.7% | 11.18 s |
| `1_attn_half` | 8.73 s | 1.4% | 0.51 s | 5.8% | 8.22 s |
| `2c_idxsetup` | 6.80 s | 1.1% | 0 | 0.0% | 6.80 s |

**The stage that is 93.3% of everything spends 591.68 s on the CPU and 3.29 s on
the GPU.**

## Why this is not a measurement artefact

The control group holds. In the **same run** with the **same instrument**,
`3_output_proj` is **47.8% GPU** — 80x more GPU-dense than the MoE stage. So this
is not a global "everything looks host-bound" artefact. The MoE stage is
distinguished by host work **specifically**, which was the pre-registered
hypothesis.

## It overturns the most striking number of the round before

I derived "17 GFLOPS, 0.08% of peak" for the expert matmuls **from wall time**.
Against measured GPU time:

    14 TFLOP / 3.29 s = 4.3 TFLOPS ~ 21% of an M1 Ultra's peak

**The GPU kernels are not inefficient at all.** The 0.08% figure was entirely an
artefact of host serialisation — precisely what `commit_wait_gpu_us`'s own doc
comment warned about: *"the per-position-commit_wait wall timers lied"*.

## A falsifier fired against me, and is honoured

The four stages' wall sum is **637.8 s** here against **875.5 s** in round 34, a
27% drop, exceeding the KPI family's own 17% spread. By the rule registered
before measuring, **round 35's absolute wall times are not comparable to round
34's**, and no cross-round wall comparison is drawn from them. The within-round
split is unaffected: one run, one instrument.

## Not established

What those 591.68 s consist of, or whether they are reducible. Naming the
mechanism was deliberately deferred to the next round — twice this session I named
a mechanism one round before I could measure it. The CPU-dequantisation
suspicion stays a suspicion.

**A fifth existing instrument** turned up while self-checking this edit:
`DS4_LAYER_PROF`, self-described as a **non-perturbing** structural profiler that
captures every committed cb and reports busy/span/bubble per cb. It is better
suited than the intrusive four-site replacement written here, and the next round
should run it as an **independent control** — two instruments agreeing is what
made round 30's duty figure trustworthy after I wrongly called its sampler
broken.

---

# Rounds 37-38: it is neither the fill nor the join -- and the I/O question is finally settled, with a mechanism

| candidate | measured | share of the 591.68 s host |
|---|---|---|
| expert pool fill (synchronous) | 23.1 s over 93 fills, **24-40 GB/s** | **3.9%** |
| prefetch join (blocking wait) | **0.0 s**, mean 0 ms over 86 binds | **0.0%** |
| GPU | 3.29 s | (0.6% of the stage) |
| **unaccounted** | **~568 s** | **~96%** |

Both were predicted to be the cause -- the fill at 0.85, the join at 0.80 -- and
both were falsified. 24-40 GB/s is unified-memory speed, so the synchronous fills
are memcpys from the decode LRU, not disk reads.

## What this settles

The expert reads -- 442 GB over the run -- are in **neither** path. They run in
the **background prefetch thread's** `fill_layer`, concurrently, and the main
thread **never waits** for them (join = 0.0 s over 86 binds). So disk time is
genuinely **overlapped and hidden**, which is self-consistent with `io busy` at
17.2% of wall.

**The contested I/O question of rounds 24-37 now has a mechanism rather than only
a ratio.** Ten rounds of I/O-flag experiments returned nulls because the reads
were never on the critical path to begin with.

## Where that leaves the time

~568 s of **main-thread CPU work** inside `encode_moe_chain_mm_qx_k_auto`,
against 3.29 s of GPU in the same stage. The remaining candidates, named by
round 38's own pre-registered falsifier: the **GEMM encode** itself, and the
`for kk in 0..k_positions` **per-slot loops**.

## Recorded, not diagnosed

The prefetch hit rate is **exactly one half** -- 21/43, then 43/86. A two-pool
double buffer with one-layer lookahead should approach 100%, and a stable exact
50% looks like systematic parity alternation. **Naming that mechanism now would
repeat what this campaign has already paid for three times**: duty cycle and pool
fill were each named and then falsified, and the 4.5x chunk lever was named and
retracted before any measurement at all.

---

# Round 40: it was I/O all along -- a synchronous `madvise` on the main thread

**Six structural candidates measured ~0.** I/O duty cycle, expert pool fill,
prefetch join, pool mutex, the router flatten, the drain plus pair loop. That run
of near-zeros was the signal to stop reading the code to guess the hotspot and
sample the process instead.

`/usr/bin/sample` on the live server, during prefill. Main thread, 9,097 samples:

| top-of-stack symbol | samples |
|---|---|
| **`madvise`** | **7,923 (87%)** |
| `pread` | 908 |
| `iokit_user_client_trap` | 807 |

A direct call, no intermediate frame:

```
prefill -> prefill_chunk -> chunk_layer -> encode_ffn_chain_k -> madvise
```

Three sites at 3,251 / 2,870 / 1,802 samples -- **exactly the three tensors**
`gate`, `up`, `down`.

## The site, `deferred.rs:11597-11607`

```rust
// Prefetch next MoE layer's expert spans while this layer's GPU
// work runs -- fill_layer is page-fault bound, so ASYNC readahead
// of L+1 turns the next refill into warm-page memcpy.
for t in [&next.gate, &next.up, &next.down] {
    libc::madvise(t.mmap_ptr, t.mmap_len, libc::MADV_WILLNEED);
}
```

**The comment says async. On macOS `MADV_WILLNEED` is synchronous** -- it blocks
until the pages are resident. So the intent, *fire-and-forget prefetch of L+1
while L's GPU work runs*, is in fact *block the main thread for the full read of
3.42 GB*. 3.42 GB at ~490 MB/s is **7.0 s a layer**, against a measured **6.9 s**.

And `chunk_pool_bind` four lines above **already spawns a background prefetch of
L+1**, so the madvise duplicates it -- synchronously, on the critical path.

## Two of my own conclusions are now wrong

- **The campaign's original "I/O-bound at ~490 MB/s" was RIGHT**, and round 31's
  "NOT I/O-bound" overturn was **WRONG** -- but for a mechanism neither side had.
  `io busy` wraps `pread_span` only, and `pread` holds 908 samples against
  madvise's 7,923. **The instrument could not see the I/O it was built to measure.**
- **Round 39's "the 6.9-vs-7.0 s agreement was coincidence" is RETRACTED.** It was
  the real signal. I had measured the wrong wait twice -- join 0.0 s, mutex 0.0 s --
  and concluded against the number instead of against my instrument.

The join's 0.0 s now makes sense rather than being a puzzle: by the time the
background prefetch is joined, the pages are already warm, **because the main
thread has already paid for them.**

## Not yet claimed

That removing it is a win. The comment says async, the platform says sync, and the
duplication is visible in the source -- but **no A/B has been run**, and this
campaign has twice had a lever read off a comment and then retracted. The fix is
*nameable*, and that is all it is until measured: move the madvise off the main
thread, or drop it and let the prefetch thread do the work it already does.

---

# Rounds 46-47: what the arm was measuring, and what the instrument can see

## The three flags were not mine to assume away

Every arm since an early round carried `DS4_SLAB_NOCACHE=1`,
`DS4_EXPERT_MADVISE=0`, `DS4_MXFP4_MM_ID=1`. The KPI script sets **none** of them.
I first read that as my own error inflating the device's difficulty -- a clean-arm
run does show the cold 43-fill pass at **39.7 s against ~255 s**.

**That reading was wrong, and the per-fill rates are what refute it:** 1.95, 1.67,
**2.27 GB/s** in that cold pass, against **0.958 GB/s** for sequential `dd bs=16m`
on this device. **You cannot beat a device's sequential rate by reading from the
device.** The page cache is serving part of it, so the clean arm does not measure
the device at all.

The arm's own comment had said so: *"Device-like (~550) vs cache-like (>5000)
decides whether F_NOCACHE can help at all."* `NOCACHE` was a deliberate choice to
keep the measurement on the cold path, and rounds 42-45's absolutes stand **as
statements about that path**.

**My actual error** was not setting those flags. It was building four rounds of
absolute conclusions on them without once verifying they were deliberate.

**Open, and the user's call, not mine:** `kpi_prefill_ms.sh` does not set `NOCACHE`,
so by the KPI's own definition cache help is permitted and a clean KPI reads higher.
Which regime the campaign grades in is a goal-level choice.

## What the instrument can detect

| | |
|---|---|
| KPI, same binary, same flags | **268.3** and **173.3** |
| spread | **54%** |
| total cost of every instrument added today | **~13 microseconds** |

Those sit **seven orders of magnitude** apart, so a baseline that lands outside
173-268 cannot be blamed on this session's edits -- an argument, not a hope. The
unconditional additions are the join/lock timers (two `Instant::now()` and two
atomics a bind); the union counter is inside a default-off flag, and the two madvise
flags leave the original code on their default path.

**A confound not to absorb silently:** during round 47's measurement a *second*
lane's `ds4-server` was running on this box (another session, another model, port
8811). It was left alone -- shared box, never kill unowned work -- but it means the
54% spread is **not** cleanly "the regime's". Separating regime from neighbour load
needs exclusive access, or concurrent load recorded beside every row.

---

## Rounds 48-49: the band, and the read measured instead of derived

### The band (round 48, 5 consecutive identical runs)

233.6, 264.9, 224.6, 227.0, 230.7 -- mean **236.2**, half-width **0.0853**. Four of
five sit inside +/-2%; 264.9 is the single high value and is **not dropped**, because
discarding a point from n=5 without a cause manufactures the band one wants.

**A half-width of 8.5% means a single-pair KPI comparison resolves only effects above
about 17%.** That is why three earlier rounds were voided wrongly: the band they were
judged against, +/-2.2%, was computed by pooling values taken under *different*
conditions, and 173.3 -- which lies entirely outside this sequence's range -- was one
of them.

**The campaign's apparent progress does not survive this.** The controlled mean is
236.2 against a recorded baseline of **261.0**, and 261.0 sits *inside* the observed
range. Baseline and current are statistically indistinguishable: **after 47 rounds
there is no measurable KPI movement in either direction.** The "+11" reported earlier
came from comparing 277.1, a value at the *top* of the range, against another single
value.

All five runs had **no neighbouring `ds4-server`**, so the spread is not another lane's
load -- a hypothesis raised in this session and withdrawn here.

### The read, measured (round 49)

The main thread's 9,097 prefill samples decompose **with nothing left over**:

| frame | samples | share |
|---|---|---|
| `madvise` (three tensor sites) | 7,923 | **87.1%** |
| `commit_wait_gpu_us` | 583 | **6.4%** |
| `chunk_attn_core_comp_idx` | 359 | 3.9% |
| `chunk_pool_bind` (fill) | 161 | 1.8% |
| `commit_wait_stage` | 62 | 0.7% |
| misc (dealloc, drop) | 9 | 0.1% |

The largest non-read frame is a **wait**: the main thread spends 6.4% waiting for GPU
completion while the GPU does **0.3-0.7%** of the stage's work, so that wait is
submission and completion latency, not compute. Worth ~21 s. **A real lever, and a
small one.**

A guess registered in this round's prediction was wrong in the way registering it was
meant to catch: `iokit_user_client_trap` was ranked first, from round 40's
top-of-stack list -- **which pooled every thread.** It does not appear on the main
thread at all.

### What this overturns

An earlier split in this file -- 237 s of read plus 60-92 s of overhead -- came from
**subtracting a read time derived as 147.06 GB / 0.62 GB/s.** The sample measures the
split directly. At 87.1% of measured totals of 296.6-337.7 s the read is **258-294 s,
and everything else is only ~43 s.**

**The target's entire budget is 236.4 s. The read alone exceeds it by 22-58 s.**

So in this regime the target is unreachable **independently of overhead** -- zeroing
all 43 s still misses -- and both read axes were already closed: not faster (0.51-0.62
GB/s against sequential `dd`'s 0.958 is the access pattern's ceiling), not smaller
(the full 256-expert union is needed).

### The one thing that is not closed

Every arm above carries `DS4_SLAB_NOCACHE=1`, which `kpi_prefill_ms.sh` **does not
set**. The regime the KPI actually specifies has never been measured. Round 50 measures
it, and its own falsifier is that a clean mean inside 216-256 would make **every
regime caveat in this file noise**.

### CORRECTION, same day: "no movement in 47 rounds" was wrong in SCOPE

The section above says the campaign shows **no measurable KPI movement in either
direction**, by comparing the controlled mean 236.2 against "a recorded baseline of
261.0". **261.0 is not the baseline.** `spec.json` says:

> `"baseline": "556 ms/token (566997.9 ms / 1019) at the default 39.7 GB budget"`

556 ms/token is the KPI formula's own `BASE_MS`, so **the baseline is KPI 0**. The
value I called the baseline, 261.2/261.0, is a **mid-campaign measurement** -- it
appears in `sim.json` as `261.2 (prefill 294.8 ms/token)` and in a three-run set
`261.2/263.3/266.0`.

So the trajectory is:

| stage | KPI |
|---|---|
| baseline | **0** (556 ms/token) |
| early rounds | ~188 (367.6 ms/token) |
| mid-campaign, three runs | 261.2 / 263.3 / 266.0 |
| round 48, five cold runs | 224.6-264.9, mean **236.2** |
| round 50, first clean run | **250.3** (305.7 ms/token) |

**The campaign moved 0 -> ~250, which is 77% of the way to 324 and a 45% faster
prefill.** What is flat is its **last ~20 rounds**: every value from mid-campaign on
lies inside one +/-8.5% band, 224-277. **The claim was right about the late rounds and
wrong about the campaign**, because it took a mid-campaign measurement for the
starting point.

**Round 49's verdict does not depend on the baseline and still stands**: at 305.7
ms/token the read is 87.1% = **266 ms/token**, while the target requires **232.6
ms/token for the whole prefill**. The read alone exceeds the target's entire budget.
