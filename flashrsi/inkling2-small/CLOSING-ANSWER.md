# WHAT CHANGED, 2026-12-09 — the rate question IS now answered, on another machine

Everything below this section was written when neither model could be held anywhere available, and
**it is still correct in its own scope**, which is the 128 GB Studio. Since then the weights were
moved to a 2010 GB four-socket aarch64 host (10.85 h, 190.58 GB, all five shards matching their
published sha256) and the rate was measured where the model is actually resident.

## The measured answer

`single-stream decode tok/s, Inkling-2-Small` against target **6.49**:

**THE TARGET IS HELD ONLY WHILE THE SLIDING WINDOW IS NOT YET FULL -- AND ONLY ON A BENCH
INSTRUMENT; see the section after next.** Five depths, three standalone
counterbalanced invocations each: **7.93 +- 0.02 at depth 0 (+22%)**, **6.51 +- 0.11 at 1024, a TIE
with the target** (runs 6.62 / 6.50 / 6.40, straddling 6.49), then **6.25 at 2048**, **5.98 at 4096
(-7.8%)** and **5.42 at 8192 (-16.5%)**. A conversation beyond about a thousand tokens misses 6.49,
so the rate a person experiences is around six, not eight.

The cost is predicted by the model file. `sliding_window_pattern` holds 48 entries, 40 windowed
layers and 8 global, so past the window only 8 of 48 keep growing: 8/48 of the below-window slope
(27.58 ms per 1024 tokens) predicts 4.60, and 4.31 was measured over 4096-8192 -- 6 percent out.
Not established: that residual exceeds the arm's own 0.4 percent spread, and every layer also carries
a relative attention of the same 1024 extent, so two capping mechanisms share an extent.

The 21 earlier measurements (6.78-8.10 across loads 25-90) are all **depth-0** figures and must not
be quoted without that qualifier. An earlier version of this section called the crossover unmeasured
and guessed 2000-2600; it is at the window, so that guess was wrong by a factor of two.

## The target is a SERVED figure from another machine, and the matched instrument is worse

`spec.json`'s own `target_basis`: **6.49 is DeepSeek-V4.1-Flash's single-slot SERVED decode, measured
on m1u.** Everything in the section above is `llama-bench` on 910c. So the comparison was unmatched on **two axes at
once** for 85 rounds — the same error class this record retracted in round 76 — and the mismatch
**favoured** the conclusion being reported, because a served path pays for sampling, detokenisation,
slot bookkeeping and a socket that a bench number never sees.

| | matched instrument (`llama-cli`: sampling + detokenisation) | vs 6.49 |
|---|---|---|
| nearly empty context | **7.07 ± 0.49**, floor **6.5** | mean +8.9%, **floor +0.15% — a TIE** |
| a realistic prompt | **≈4.18 ± 0.69**, ceiling 4.9 | **−36%; even the ceiling is −24.5%** |

The instrument costs **~11%** at an empty context (+15.4 ms per token) and is **28× noisier** than
the bench arm (7% vs 0.25%), because it generates once with nothing to average.

**So on a like-for-like instrument the model clears 6.49 only on a nearly empty context, and there
only on the mean.** The `7.93 / +22%` figure above is a bench number at `n_ctx`=256 set against a
served number from another machine; quote it only with both qualifiers.

**The host axis cannot be closed**: 6.49 was measured on m1u and this model does not fit on m1u in any
configuration, so even the matched comparison is a 320-core server against a desktop. **The deployment
answer was always the stronger one and is unchanged — the Studio cannot run this model at all.**

**Why the exact matched crossover is not pursued**: this build ships only `llama-bench` and
`llama-cli`, no tokenizer and no server. Bench takes an exact `-d` depth but skips the sampling;
cli pays it but can neither set nor report a token depth. The two cannot be made to meet — a property
of the build, not a gap in effort — and the verdict never needed it, since the realistic arm's
*ceiling* is already a quarter below target.


| threads confined to | tok/s | spread across invocations |
|---|---|---|
| **1-2 NUMA nodes** | **7.95-8.07** | 0.7-2.4% |
| 4 nodes | 4.61 | 46% (3.39 / 7.07 / 3.38) |
| unconfined (8 nodes) | 4.03-4.58 | 20-44%, bimodal: ~7 or ~3.2 |

**The lever is thread placement, not memory.** Memory width is worth under 4%. Best command:
`numactl --cpunodebind=0,1 --membind=all llama-bench -p 0 -n 128 -t 32 -r 5 -lm auto`.

**Quote the floor across conditions, not a tight figure from the quietest hour.** The two tightest
numbers this campaign produced -- 7.05 +- 0.04 and 8.063 +- 0.006 -- were each contradicted by their
very next invocation, because the benchmark reports the scatter inside one process. An earlier
version of this section said 7.74 +- 0.14 and attributed it to memory binding; both are superseded.

Read from the file rather than from its name: `arch=inkling2`, **593.72 B parameters**, 177.48 GiB,
48 layers, 384 experts, 8 used per token. "Small" is a family position, not a size.

## What that does and does not settle

**It settles** the only question this campaign could actually measure: on hardware that can hold the
model, Inkling-2-Small clears 6.49 tok/s single-stream when the machine is quiet, and does not when
it is busy. The figure is conditional and saying so is the point — an unconditional number would be
the more impressive and the less true one.

**It does not settle whether retiring DeepSeek-V4.1-Flash was justified**, for three separate
reasons, none of which more measurement would fix:

1. **The host is not the deployment target.** The number comes from a shared 2 TB server. The
   finding below — that the Studio cannot hold 190.6 GB at all — is untouched and is the more
   decision-relevant of the two. The retirement swapped a model that does not fit for another model
   that does not fit.
2. **The capability axis was closed by decision, not by measurement**, on 2026-12-08, by accepting
   Inkling-2-Mini's **19/20 at 24.4 tok/s** as the practical answer. No rate number reopens it.
3. **"As capable" was never given a threshold**, and no run could have supplied one. A campaign can
   measure against a target; it cannot invent the target it is measuring against.

## So the answer to the question as asked

**The campaign cannot say whether the retirement was justified, and that is a finding about the
question rather than a failure of the work.** What it can say, with measurements behind each clause:

- Inkling-2-Small is **not deployable on the Studio at all** — 190.6 GB against a 115.4 GB working
  set, measured, not assumed.
- **Inkling-2-Mini is**, and was accepted at 19/20 and 24.4 tok/s.
- On a machine that can hold it, **Inkling-2-Small clears the 6.49 target when quiet (7.74) and
  misses it when busy (5.3)**.

## Status of the loose ends, corrected 2026-12-09

1. **The ordering effect is ANSWERED, not open** (round 76). A multi-cell invocation under-reports
   **every** cell by **20-31%** versus a standalone run of the same cell, with a **16.7%** gradient
   by position inside it, monotone across thread counts going 32/24/32 — so it tracks position, not
   threads. It is *not* a warm-up ramp: a standalone run is cell 1 of 1 and should be least warmed,
   yet it is best by a fifth. Mechanism unknown and deliberately not guessed.

2. **The Studio capability set is OPTIONAL and blocks nothing — I had this wrong and reported it as
   a blocker six times.** The capability axis was **closed by the operator's judgement** on
   2026-12-08, accepting Inkling-2-Mini's 19/20 at 24.4 tok/s. `spec.json` says so itself, and says
   what no run can supply: *whether* 19/20 on that set is what "as capable" MEANS is a judgement,
   and it has been made. The pre-registered threshold exists so a late run could not be fitted to
   its own result — not because a run is needed. Running it would add information and change no
   decision.

3. **The load-robustness comparison needs a host that is busy of its own accord.** One
   supercritical point per binding so far (interleave 5.26 at load 110 did not collapse; membind
   4.87 at load 97 did), which is a comparison and not a law. Making the machine busy in order to
   measure it is not something to do to other tenants.

## The findings worth more than the number

- **Two points support a direction, never a mechanism.** I asserted host load as the cause,
  refuted myself when it looked flat, then reinstated it as a threshold. Flat inside the subcritical
  range is not flat.
- **The dense controls were wrong, not merely wide.** They implied 13.7–25 tok/s; the answer is
  7.74. A dense model's decode rate does not bound a 594B sparse MoE's on the same host in either
  direction — and an earlier round refused to predict from them while still using them as a floor.
- **A multi-cell benchmark invocation under-reports by 20–31%**, with a 16.7% gradient by position
  inside it, so every thread sweep in this record is tilted. The headline figure escaped only
  because it was taken from three standalone invocations.
- **A benchmark's own ± is within one process.** The same cell read 7.05 ± 0.04 and then
  6.08 ± 0.31. Quote at least three independent invocations and use their spread.

---

# The question this campaign was given, and the answer the measurements support

**The question.** DeepSeek-V4.1-Flash was retired on the judgement that Inkling-2-Small
would be "as capable". The campaign's job was to turn that judgement into a measurement.

**The answer: the judgement cannot be checked on this machine, and the reason is not that
the work is unfinished.**

## Three measured facts, each verified by byte count rather than by reputation

| model | size on this machine | fits 128 GB? |
|---|---|---|
| Inkling-2-Small UD-IQ2_XXS | 190,584,243,104 B = **190.6 GB** (5 shards, verified) | no |
| DeepSeek-V4.1-Flash UD-IQ1_S | 232,979,608,475 B = **233.0 GB** (5 shards, shard 1 is a 5.8 MB header) | no |
| DeepSeek-V4.1-Flash IQ2_XXS-Q2_K-imatrix | 365,713,686,528 B = **365.7 GB** (single file) | no |

The host is a 128 GB Apple Silicon machine whose Metal backend reports a
`recommendedMaxWorkingSetSize` of 115,448.73 MB, and whose CPU and GPU draw on the **same**
physical memory -- measured in round 4, not assumed.

## So, under llama.cpp, neither side of the comparison runs here

For Inkling-2-Small this was measured three ways and then derived:

- full GPU: the **first** Metal command buffer fails with
  `kIOGPUCommandBufferCallbackErrorOutOfMemory` (round 2);
- full CPU (`--cpu-moe`): llama.cpp **allocates** the experts rather than streaming them;
  RSS climbed to 79.4 GB on the way to 151 GB with 14 MB of pages free (round 4);
- every `--n-cpu-moe N` split: CPU holds N x 3.15 GB and GPU holds (48-N) x 3.15 + 39.6 GB,
  which sums to 190.6 GB for **every** N, on one shared memory (round 5);
- the smallest quantisation, UD-IQ1_S at 171.7 GB, is closed by the same arithmetic.

DeepSeek-V4.1-Flash is larger still, at 233.0 GB or 365.7 GB, so the same wall applies to
it a fortiori.

## The finding

The only engine that ever ran DeepSeek-V4.1-Flash on this machine is the **streaming
`ds4_metal` path**, which never makes the weights resident. It was retired together with
the model, and it does not implement `inkling2`.

**So the retirement removed the only instrument that could have checked the belief that
justified it.** That is not a gap in this campaign's effort; it is a property of the
decision. Any verification needs one of: `inkling2` support in the streaming engine, or a
host with more memory than this one.

## What IS measured, and what it does not say

The Inkling-2 that **does** run here is **Mini**, 8.1 GB:

- **19 of 20** on a capability set fixed in advance, **zero wrong answers**, decode median
  **24.4 tok/s** (n=20, range 20.4-24.9);
- its one non-pass, `fp1`, is a **termination failure, not ignorance**: a sibling quant
  answers it in one sentence while this variant exhausts 320, 1536, 4096 and 8192 tokens;
- and the two Mini arms both score 19/20 **on different tasks**, so a pass count cannot
  tell them apart.

**This does not answer the original question.** Mini is not Small, and the
DeepSeek-V4.1-Flash arm **never ran** -- so no "as capable as" statement exists, in either
direction. Anyone quoting one is quoting a judgement, not a measurement.

---

# Addendum, 20:40Z -- which of the two remaining paths actually exists

The answer above left two ways to make the judgement checkable: implement `inkling2` in
the streaming engine, or measure on a host with more memory. The second was worth pricing
before anyone chose, so the fleet's memory was measured rather than assumed.

| host | RAM | enough for 190.6 GB (Small) / 233.0 GB (DS4)? |
|---|---|---|
| m1u (this box) | **128 GB** | no / no |
| adablue | **62 GB** | no / no |
| mini | **16 GB** | no / no |
| ops | **not probed** -- `ssh` returned "Connection closed by UNKNOWN port 65535" | unknown |

So **no reachable host qualifies**, and the largest memory in the fleet is the 128 GB this
campaign already proved insufficient. That does not make the second path impossible: `ops`
is an Ascend box and that class of machine often carries several hundred GB of host RAM,
but it could not be reached from here, so its memory is **unknown, not small** -- a probe
through whatever route it does answer on would settle it.

**What this changes for the decision.** Unless `ops` or some host outside
`~/coord/agents.json` turns out to have the memory and a route, implementing `inkling2` in
the streaming engine is not one option among two -- it is the only path that exists on
this fleet. Note what that engine already demonstrated: it held a 145 GiB model on this
same 128 GB machine by never making the weights resident, which is the exact capability
both of these models need.

---

# Addendum 2, 20:50Z -- path (2) exists on 910c and is priced out by its link

`ops` is still unreachable: its `ProxyJump laptop` fails at `localhost:2422`, connection
refused, so the tunnel it needs is not up. But probing further found a host that does
answer and **does** have the memory.

**910c: aarch64, 320 cores, 2010 GB RAM, `/data` with 732 GB free of 16 TB.** Two
thousand gigabytes holds Inkling-2-Small's 190.6 GB and DeepSeek-V4.1-Flash's 233.0 GB at
once, with room to spare. And capability does not depend on the host, so the capability
comparison the original question actually asks for **could** be run there even though the
decode-rate KPI is defined on m1u.

## A correction, made immediately

A first look reported `/data/czq/DeepSeek-V4.1-Flash` as the weights already being
present. **That was wrong.** The directory is **17 MB**: a `config.json`, a tech-report
PDF and an `encoding/` folder. It is metadata, not a model, and it belongs to another
user. A `find /data -maxdepth 3 -name '*.gguf'` returns **nothing**. Neither model is on
910c in runnable form. The error was reading a directory NAME as its contents, which is
the same mistake as trusting a commit id for content presence.

## What that leaves, measured

- 910c has **no internet egress**: `urlopen("https://huggingface.co")` fails with
  `[Errno 101] Network is unreachable`. So it cannot fetch the weights itself.
- Therefore both models must be pushed from here: 190.6 + 233.0 = **423.6 GB**.
- The link was measured rather than guessed: **64 MB in 129 s = 0.50 MB/s**. That is now a
  point value, not the bound first recorded here; the bound said "below 0.53 MB/s and over
  nine days" and the measurement landed just inside it. At 0.50 MB/s, 423.6 GB takes
  **237.2 hours = 9.9 days**.

## The decision this leaves

Path (2) is not impossible, it is **priced out**: a nine-day-plus transfer to a shared
320-core box, under its rule that work goes through `task-submit`, to answer a question
that path (1) answers on hardware already holding the weights. Unless the link is far
better than its measured bound, or someone moves the drives physically,

**implementing `inkling2` in the streaming `ds4_metal` engine is the only practical path**
-- and that engine already did the hard part once, holding a 145 GiB model on this 128 GB
machine by never making the weights resident.

---

# Addendum 3, 21:00Z -- what path (1) actually costs, by precedent rather than by assertion

The answer above asserted that the streaming engine "already did the hard part once". That
deserved evidence, so the engine's shape was read rather than described.

**It has no architecture dispatch table.** Every `general.architecture` site in
`ds4_engine` is a `write_str` building a GGUF header for a fixture, not a read that routes
a model. Support is **one source path per model family**, so adding `inkling2` is not
registering an entry; it is writing a path.

What a path has cost, measured in lines:

| precedent | lines | why it is or is not the right analogue |
|---|---|---|
| `glm5_stream_metal.rs` + `glm5_ref.rs` | **4,889 + 1,192** | **the right analogue**: a large MoE that does NOT fit in 128 GB and must stream its experts |
| `qwen_session.rs` | 2,410 | a poor analogue: Q4_K, fits in memory, single command buffer |

So path (1) is roughly a **5,000-6,000 line** model path by its closest precedent, not a
small change. The assertion that the hard part is done is still right, but it should be
stated precisely: what exists is the **streaming MoE machinery** -- per-expert small
no-copy slices into a q8/IQ4 weight file, the residency discipline, and the measured
knowledge that indexing into one big resident buffer thrashes 11-38x for a non-fitting
model. Inkling-2-Small's geometry is structurally the same problem GLM-5.2 posed: 48
blocks, 384 experts with top-8 routing, 3.15 GB of experts touched per token.

**The honest form of the recommendation**, then: path (1) is the only path that exists on
this fleet, and it is a multi-day engine job whose risky part is already solved and
measured, not a configuration change. The operator should choose it knowing that, not
knowing my earlier phrasing.

---

# Addendum 4, round 10 -- the 9.9 days was wrong, and it was my inference that was wrong

Addendum 2 above says 910c "has **no internet egress**", citing
`urlopen("https://huggingface.co")` -> `[Errno 101] Network is unreachable`, and prices
path (2) at 9.9 days because the 423.6 GB must therefore be pushed from this machine at
0.50 MB/s. **One endpoint was tested and the conclusion was written about the host.**

Measured from 910c, 2026-12-07:

| endpoint | result |
|---|---|
| `hf-mirror.com` | **HTTP 200** |
| `modelscope.cn` | **HTTP 302** |
| `pypi.tuna.tsinghua.edu.cn` | **HTTP 302** |
| `huggingface.co` | 000 -- the one endpoint addendum 2 tried |

No proxy environment, no `pip.conf`: the egress is **direct**. And the weights are really
there, verified by byte count rather than by repo name -- both mirrors return
`content-length 11953184` for `UD-IQ2_XXS/Inkling-2-Small-UD-IQ2_XXS-00001-of-00005.gguf`,
equal to the local shard, while the same filename without the directory prefix 404s.

## The corrected price, measured at three levels of parallelism

Every figure is bytes on disk from `stat`, divided by wall clock -- never curl's own
summary. The 8- and 16-stream runs used byte ranges 1 GiB apart, so no two streams read
the same bytes.

| route | rate | 423.6 GB (both models) | 190.6 GB (Inkling only) |
|---|---|---|---|
| 910c pulls, hf-mirror, 1 stream | 0.10 MB/s | 46.8 days | 21.1 days |
| this host pushes (addendum 2) | 0.50 MB/s | 9.9 days | 4.4 days |
| 910c pulls, modelscope, 1 stream | 1.05 MB/s | 4.67 days | 2.10 days |
| 910c pulls, modelscope, **8 streams** | **4.93 MB/s** | **1.00 day** | **11.9 hours** |
| 910c pulls, modelscope, 16 streams | 4.37 MB/s | 1.12 days | 12.1 hours |

Three things in that table were not predicted and matter:

1. **hf-mirror is five times worse than pushing from here.** Had it been the only mirror
   tried, this addendum would have concluded the opposite of the truth.
2. **~1 MB/s is a per-connection cap, not 910c's path** -- 8 streams give 4.69x.
3. **But the scaling stops.** 16 streams give **0.89x** of the 8-stream figure, with 10 of
   16 streams shaped under 15 MB. A **shared** limit binds at about 4.4-4.9 MB/s. The
   round's registered falsifier for "per-connection cap" therefore fired, and the honest
   ceiling is "about 5 MB/s", not "as many streams as you like".

## What this does and does not change for the decision

**Changes:** path (2) is no longer priced out by its link. It is about **one day** of
downloading for both models, or **half a day** for Inkling-2-Small alone, onto a box that
already has 2010 GB of RAM and 718 GB free on `/data`. Against path (1) -- a 5,000-6,000
line model path in the streaming engine by the GLM-5 precedent -- that is the cheaper
option by a wide margin, and the recommendation in addendum 3 **inverts**.

**Does not change, and must be said in the same breath:**

- The inversion is **marginal against its own declared threshold**. The round declared
  before measuring that under-a-day needs 4.91 MB/s; the 8-stream run gave 4.93, a 0.4%
  margin, and the 16-stream retest came in *below* it. "About one day" is the claim; "under
  a day" is not.
- **DeepSeek-V4.1-Flash on a domestic mirror is UNCONFIRMED.**
  `unsloth/DeepSeek-V4.1-Flash-GGUF` is `record not found` on ModelScope and 404 on
  hf-mirror; the `-1017` variant probe returned a 302 with a 1116-byte body, which is a
  page, not a file. So the 423.6 GB figure describes a plan that is **half verified**. The
  Inkling half is confirmed. If DS4 has to be pushed from this host it is 233.0 GB at
  0.50 MB/s = 5.4 days unless parallel push scales the way parallel pull does, which is
  **unmeasured**.
- 910c is a **shared 320-core box** whose rules route work through `task-submit`, and
  `/data` is not writable at its root (`HOME=/data/yuyijun` is). Spending it is the
  operator's call.
- Nothing here measures capability. The 20-task set is host-independent, so if the weights
  land the comparison becomes runnable -- but **it has not been run**, and no "as capable
  as" statement exists in either direction.

---

# Addendum 5, round 11 -- the operator chose path (1), and the tensor table revises its price

Addendum 3 estimated path (1) at ~5,000-6,000 lines and said "the risky part is already
solved", resting on round 5's geometry. Round 11 read the GGUF tensor table of all five
shards, with every figure reconciled two independent ways against each shard's data
section exactly. See `predictions/round11.md` for the full derivation.

**The memory question: path (1) is sound, and by more than was claimed.**

| | round 5 | measured |
|---|---|---|
| non-expert weights, resident | 39.6 GB | **5.839 GB** |
| per-token top-8 expert slices | 3.15 GB | **3.849 GB** |
| streaming working set | 42.75 GB | **9.688 GB** -- 11.9x under the 115.4 GB limit |

It still fits at **ctx 262,144** (61.2 GB). Only the file's declared 1,048,576 does not
(215.9 GB). And per-expert slices are contiguous, whole quant blocks (82,944 and 41,472
blocks of 256, no remainder), each tensor inside a single shard -- so the GLM-5 no-copy
slice machinery really does transfer. That part is now checked rather than asserted.

Note that both of round 5's terms were wrong by ~33 GB with opposite signs while their sum
matched the file to 0.1%. A decomposition that reproduces a known total is not thereby
validated.

**But "the risky part is already solved" is true of the memory machinery and false of the
model.** `inkling2` carries operators GLM-5 does not: attention sinks, a relative-position
mechanism beside RoPE, QK-clip, and four 4-wide causal convolutions that a decode loop must
keep state for. And **8 of the 48 blocks are structurally different** -- three input norms
and two conv projections exist in 8/48 blocks only, `attn_norm` in 40/48 -- so with
`sliding_window 1024` declared, the engine needs **two block variants**, not one
parameterised block. The 5,000-6,000 lines are still the right order; they are not in the
place the estimate put them.

**And the wall has moved from memory to bandwidth.** A token touches 3.849 GB of expert
slices out of a 184.73 GB pool of which at most ~115 GB can be resident. Under uniform
routing that is ~1.45 GB per token off the drive, so **6.49 tok/s would demand ~9.4 GB/s
sustained in 9.5-12.4 MB random reads.** That is arithmetic on measured quantities under
one named assumption, not a measurement of the drive -- and measuring the drive and the
routing distribution is the next thing worth doing, because if the requirement holds, path
(1) would deliver a working engine that still misses the target.

---

# CORRECTION, 2026-12-07 22:20Z -- three numbers used all day were wrong

Measured from the **tensor table** of all five shards (1,092 tensors, headers only), by
`flashrsi/inkling2-stream/gguf_inventory.py` in the private tree. The accounting is
self-checking: the per-dtype byte sum is **190.6 GB, equal to the byte-verified file
total**, so nothing is unaccounted for.

| used all day | MEASURED | source of the error |
|---|---|---|
| experts **151 GB** | **184.7 GB** | derived from an assumed 8.2 MB per expert |
| non-expert **39.6 GB** | **5.8 GB** | the residue of that wrong expert figure |
| active per token **3.15 GB** | **≈3.66 GB** | same assumption, propagated |
| per expert **8.2 MB** | **9.54 MB** (blk.0; varies by layer, four dtypes) | never measured until now |

The expert tensors are `ffn_down_exps` (IQ3_XXS at blk.0) and **`ffn_gate_up_exps`**, which
is **fused** -- gate and up in one tensor, `ne = [4608, 4608, 384]` -- so there are 2
expert tensors per block and 96 in all, not 3 and 144. Expert dtypes across the model:
**IQ2_S, IQ2_XXS, IQ3_XXS, IQ4_XS**, a mixed UD quant.

**What this does NOT change.** The model is 190,584,243,104 bytes, byte-verified, against
128 GB; that figure was always measured and is untouched. Every conclusion that rests on
it stands: the first-command-buffer out-of-memory, the host allocation on the CPU path, the
sum over every `--n-cpu-moe` split, and the stop condition.

**Where it makes the case sharper.** Round 5's derivation wrote the split as
`N x 3.15 + (48-N) x 3.15 + 39.6`. The sum was right by construction but the parts were
wrong, and the corrected parts are more decisive, not less: **the experts ALONE are
184.7 GB**, so no placement of them fits a 128 GB machine, and the GPU-side remainder is
5.8 GB rather than 39.6 GB -- which means the failure was never about the non-expert
weights crowding the device.

**Historical files are deliberately NOT rewritten.** `predictions/round*.md` and the
`sim.json` entries record what was predicted and believed when each round ran; correcting
them in place would misrepresent the record. This correction is appended where it is read
forward from.

---

# Addendum 3, 2026-12-08 -- path (1) was BUILT and MEASURED, and it retires on evidence

**First, a correction about how this round came to exist.** `00-READ-FIRST.md` says this
campaign is stopped, that `crsi go` will keep saying READY, and that without reading it "the
next session follows READY and spends a day re-deriving a closed result." A session did
exactly that, and read the file only afterwards. The file predicted its own reader's failure
mode and was right.

**But the work was not a re-derivation.** This answer identified one path as the only one
existing on this fleet -- *"implementing `inkling2` in the streaming engine is not one option
among two"* -- and could only price it, at 5,000-6,000 lines by the GLM-5 precedent. Its
expert-streaming core now exists and has been measured.

## What was built

Four Metal kernels and five addressed entry points covering **all four** of this model's
expert quantisations -- IQ2_XXS and IQ2_S pair-SwiGLU, IQ3_XXS and IQ4_XS down-sum -- each
reading **one no-copy view per active expert**, so a layer touches only its 8 routed experts
of 384. Both layer types chain gate-up and down in one command scope with the intermediate
resident. Each kernel was checked against an independent reference **on the model's own
bytes**: 9.7e-6, 2.9e-6 and 2.6e-7 relative error, the fourth pre-existing.

## What it measures

| | bytes | measured | rate |
|---|---|---|---|
| a layer of blocks 0-39 (IQ2_XXS + IQ3_XXS) | 76.3 MB | 430.4 ms (se 16.1, n=3) | 177 MB/s |
| a layer of blocks 40-47 (IQ2_S + IQ4_XS) | 99.5 MB | 555.5 ms (se 9.6, n=3) | 179 MB/s |

`40 x 430.4 + 8 x 555.5` = **21.66 s a token = 0.046 tok/s**, with nothing extrapolated. The
per-token geometry used is **3,848,601,600 B**, which reconciles byte-for-byte with round 12's
independent parse, so the two sessions' geometries agree exactly.

Confirmed in the regime a real decode lives in: six consecutive layers on disjoint expert sets
gave **430.8 ms (se 19.9, n=6)** against 430.4 in isolation, with a least-squares trend of
+11.1 ms a layer at **t = 0.94**. The isolated rate is the sustained rate.

## Why it cannot be made to reach the target

- **The device, not the engine.** One reader saturates the volume at **242 MB/s**; two, four
  and eight streams all give about 202, i.e. 17 per cent worse and then flat. The engine runs
  at 73 per cent of that ceiling, so all its remaining headroom together is **1.37x**.
- **That headroom is not available.** Over the *same* sixteen scattered ranges a plain
  sequential reader takes **501.5 ms (se 11.1)** where the engine takes **419.7 (se 10.0)** --
  the engine is 16 per cent *faster*, t = 5.5. The gap to the contiguous rate is the scatter,
  and closing it would need a token's 8 experts of 384 to be contiguous on disk, which routing
  chooses per token.
- **Nothing unmeasured can bridge it.** Stacking every remaining factor, including
  combinations this machine cannot be made to run: all the engine headroom gives 0.063 tok/s;
  plus 50 per cent expert reuse across tokens, 0.126; plus 90 per cent reuse, implausible for
  8-of-384, 0.629; on the fast internal disk, which has **88 GB free** against a 190.6 GB
  model, 1.299; that **and** half the experts cached, 2.598. **Resident in RAM: 52 tok/s.**

## So the recommendation inverts again, and this time on a measurement

**The target is a residency target.** Every non-resident scenario falls short; only keeping the
weights in memory reaches 6.49, and it overshoots eightfold.

| path | status before | status now |
|---|---|---|
| (1) `inkling2` in the streaming engine | the only path that exists on this fleet; priced at 5-6k lines | **built and measured: 0.046 tok/s, ceiling 0.063. Retired on evidence, not on cost** |
| (2) a host with the memory | re-priced by round 10 as the cheaper one, ~11.9 h for Small over ModelScope at 4.93 MB/s | **the only path that can reach the KPI**, because residency is the only regime that does, and 910c holds 2010 GB |

What stands unchanged from this answer: the capability question is still unanswered in either
direction, the DeepSeek-V4.1-Flash arm still never ran, and **choosing between the paths is
still the operator's decision and not a round**. What changes is that path (1) no longer needs
choosing -- it has been measured, and the engine that resulted is reusable on any host and any
GGUF of this family, where on a machine that can hold the weights it would not be reading from
a drive at all.

The engine's own one-page record, with the four claims this campaign withdrew and what
withdrew them, is `flashrsi/inkling2-stream/VERDICT.md` in the private tree.

---

# Addendum 6, 2026-12-08 -- the unconfirmed half of path (2) is CONFIRMED, by byte count

Addendum 4 priced path (2) at about one day for both models and flagged the price as **half
verified**: `unsloth/DeepSeek-V4.1-Flash-GGUF` was `record not found` on ModelScope and 404 on
hf-mirror, and *"the `-1017` variant probe returned a 302 with a 1116-byte body, which is a
page, not a file."*

**It is there.** `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` on ModelScope carries nine quant
directories -- UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-IQ3_S, UD-IQ3_XXS, UD-Q2_K_XL, UD-Q3_K_XL,
UD-Q4_K_XL, UD-Q8_K_XL -- plus `mmproj` files and the imatrix.

| | on the mirror | this record's local figure |
|---|---|---|
| DS4-Flash **UD-IQ1_S** | 5 shards, **232,979,608,420 B = 233.0 GB** | 232,979,608,475 B |

**The two agree to 55 bytes in 233 GB**, a relative difference of 2.4e-10, with the same
five-shard layout and the same 5.8 MB header shard. UD-IQ2_XXS is also present at 300.5 GB
over six shards.

## Why the earlier probe missed it, which matters more than the answer

The repository's **web** URL serves a 302 and an HTML page; the **file API** path serves the
file. The earlier probe read the redirect as absence -- a label taken for a payload. The
repository name it tried was, in the end, exactly right.

## The corrected price, now fully verified

| | at the measured 4.93 MB/s, 8 streams from 910c |
|---|---|
| Inkling-2-Small, 190.6 GB | **10.7 h** |
| DS4-Flash UD-IQ1_S, 233.0 GB | **13.1 h** |
| **both, 423.6 GB** | **23.9 h = 1.00 day** |

910c's **2,010 GB** holds both models resident at once with 1,586 GB to spare, and `/data` has
718 GB free, enough for the 423.6 GB on disk.

## What this settles for the decision

Both halves of path (2) are now verified: the weights exist on the mirror whose rate was
measured, and the host has the memory. That matters beyond the transfer, because **residency
is the only regime that reaches the KPI target** -- this campaign's engine work measured a
streaming ceiling of 0.15-0.17 tok/s on a 128 GB machine against a target of 6.49, while
resident weights clear it eightfold. A host that can hold the weights answers the decode KPI
*and* makes the host-independent 20-task capability comparison runnable, which is the original
question.

The caveats that remain are the ones addendum 4 already named and none of them is a
measurement: 910c is a shared 320-core box whose work goes through `task-submit`, `/data` is
not writable at its root, the one-day figure has a 0.4 per cent margin against its own
declared threshold with the 16-stream retest below it, and **spending that box is the
operator's call.**

---

# Addendum 7, 2026-12-08 -- the DeepSeek-V4.1-Flash arm is RUNNABLE here, and the capability question does not need the speed target

Two statements above need correcting, and together they move the original question much closer
to answerable than this record has it.

## 1. "It cannot be run here" is true of llama.cpp and false of this codebase

The answer says the DS4-Flash capability arm *"never ran ... It cannot be run here: see
above"*, pointing at the arithmetic that neither model fits under llama.cpp. But the same
answer also records that the streaming `ds4_metal` path **did** run DS4-Flash on this machine
and was *"retired together with the model"*.

Checked rather than assumed:

| | found |
|---|---|
| the weights | **all five UD-IQ1_S shards are on local disk**: 49.1 + 48.9 + 24.4 + 110.6 GB + a 5.8 MB header = **233.0 GB**, plus the 365.7 GB imatrix variant |
| the engine | `v41_bridge.rs` 539 KB, `v41_step.rs` 122 KB, `v41_gpu.rs`, `v41_runner.rs`, with a complete decode API -- `open`, `prefill`, `step`, `step_batch`, `snapshot` |
| that it ran | the `v41-flash-decode` campaign recorded **103 attempts**, best **9.619 tok/s** four-slot served, byte-identical |
| why it stopped | its `STOP.md`: *"closed 2026-12-07 -- the model is retired"*, a **user decision**, and *"code levers are default-on and byte-identical; nothing is reverted"* |

So what stands between this machine and the DS4-Flash arm is **a retirement decision, not a
technical wall**. Reviving a model the operator retired is the operator's call, which is why
this addendum records the possibility rather than taking it.

## 2. The capability comparison does not need 6.49 tok/s

The decode KPI and the capability set are different measurements, and only the first has a
rate target. The 20-task set is host-independent and short. At the streaming engine's measured
ceiling on this machine -- **0.15-0.17 tok/s**, from addendum 3's engine work and this
campaign's drive measurement -- a 200-token answer takes about **20 minutes**, so a 20-task
set is one **overnight** run. Slow is not unrunnable.

## What the original question now costs

| arm | what it needs |
|---|---|
| **DeepSeek-V4.1-Flash** | **nothing new**: engine in the tree, weights on local disk, 9.6 tok/s measured. Needs only the decision to run a retired model |
| **Inkling-2-Small** | the non-MoE part of a model path -- attention sinks, QK-clip, the four 4-wide causal convolutions and the two block variants addendum 5 names -- since its **expert-streaming core now exists and is verified**; or the weights on a host that can hold them, which addendum 6 prices at **10.7 h** for this model alone |

Addendum 6 priced moving **both** models at 23.9 h. If the DS4 arm runs here, **only Inkling
needs moving: 10.7 h**, and the 233.0 GB already on local disk need not cross the link at all.

Nothing here is a measurement of capability: **no "as capable as" statement exists yet, in
either direction.** What has changed is that both arms are now priced in hours of work rather
than being closed.

---

## Addendum 8 (2026-12-08) -- the model LOADS AND GENERATES on this host, so the stop's cited clause is refuted

The stop rule's third clause -- *"the model proves unloadable on this host for a reason not
fixable here"* -- is **false**. Inkling-2-Small UD-IQ2_XXS generates here.

| | |
|---|---|
| configuration | reference loader, **no offloaded layers, file mapped**, no option that allocates the experts |
| exit code | **0** |
| rates, the loader's own report | **prompt 0.1 tok/s, generation 0.2 tok/s** |
| load | ~16 min, resident size to 91.6 GB |
| memory, throughout | **wired flat 2.3 GB, swap growth 0, reclaimable never below 51 GB** |

**Why the three earlier measurements missed it.** All three put the weights in memory: full
GPU offload, the option that **allocates** the experts, and every split of that option. Mapped
pages are file-backed and **evictable**, and the figure that measures what cannot be evicted --
wired -- never moved. That is how a model larger than memory runs slowly rather than not at
all.

**The speed verdict stands, and is now stronger.** 0.2 tok/s against a 6.49 target is **32x
short**, measured by the declared instrument rather than inferred from a proxy. It also
**independently confirms** the streaming campaign's corrected ceiling for a complete engine
with a ~115 GB resident expert cache, 0.15-0.17 tok/s: a different engine with a different
cache mechanism lands at 0.2, slightly better for the stated reason that the load had just
warmed the hottest 91.6 GB.

**What changes is the capability question, and it changes completely.** It is answerable on
**this** machine:

| at 0.2 tok/s | |
|---|---|
| 200-token answer | ~17 min |
| the 20-task set | **~5.6 h, one overnight run** |

No 10.7-hour transfer to the 2 TB host, and no finished streaming engine, is required to ask
whether this model is as capable as the one retired for it. Addendum 7 established the
DeepSeek-V4.1-Flash side is runnable here too, at 9.6 tok/s with its levers default-on. **So
both arms of the comparison are now runnable on this machine, and what remains is a decision
rather than a capability gap.**

**Caveats, so the number is not read past its evidence.** 0.2 is a **best case**: a dozen
tokens on the warmest possible cache, right after a load that touched 91.6 GB; a long
generation rotates that cache and may run slower, though at half the rate the task set is
still one overnight run. The loader rounds to one decimal, so this is 0.2 +/- 0.05. And the
prompt was trivial: this measured whether it RUNS, not whether it answers well.

**An error of mine precedes this, and it is the kind this file exists to stop.** I ran this
exact configuration once before and **killed it at 9:15 and 91.2 GB**, reading macOS's
`Pages free` of 0.1 GB as an emergency. The reclaimable headroom at that moment was ~95 GB and
wired was 2.2 GB: there was no pressure, and the pages were evictable exactly as the
prediction said. **The run I stopped was the run that would have answered this.** Round 4's
"14 MB of pages free" may be the same misread -- the free-page count does not measure pressure
on this platform; `inactive` plus `purgeable`, with wired and swap growth, does -- although
round 4's configuration genuinely allocated, so its verdict is not overturned by this.

---

## Addendum 9 — the operator decided, 2026-12-08

Three decisions, given directly:

**1. Move the weights — APPROVED and RUNNING.** 190,584,243,104 B in five shards, ModelScope to
the 2010 GB host, single resumable stream, per-shard Sha256 verified on arrival. Started 13:56:57Z
in `tmux` session `inkfetch`; shard 00001 completed and **verified** within three seconds, shard
00002 under way. Priced at about ten hours at the rate measured twice today; resumable and
hash-checked, so a slowdown costs time and not the transfer.

**2. Stop the services — APPROVED, not yet executed.** The signal was refused by the recording
session's own automated permission check, not by the operator, and the command was handed back
rather than worked around. Targets, by binary path: **pid 74410**, the DeepSeek-V4.1-Flash-1017
Coder on `:8017`, **26.6 GB**; **pid 74386**, MiniCPM-V-4.7 on `:8011`, **9.75 MB** and therefore
immaterial. A third large process, `glm53_token` at ~30 GB, is **not** a target: unowned, Metal,
and a mid-dispatch kill risks a GPU wedge that only a reboot clears.

**3. "As capable" — CLOSED BY DECISION.** The operator accepts **Inkling-2-Mini's 19 of 20 at
24.4 tok/s** as the practical capability answer. This matters for how the record reads: item 4 of
*what the campaign DID NOT answer* -- that the threshold for "as capable" was never defined in
this spec -- is now closed, and it is closed **by a decision rather than by a measurement**. No
run could ever have supplied that threshold. What closes it is the operator choosing a sibling
model's measured, audited score as sufficient.

### What the campaign now is

| axis | state |
|---|---|
| **capability** | **closed by decision**: Mini 19/20 at 24.4 tok/s, two independent arms, audited |
| **rate** | **reopened, and this is the point of the transfer.** Every rate measured here -- 0.011 to 0.5 tok/s -- was measured where the page cache cannot hold a 190.6 GB model, with the hit rate and not the engine picking the end. Resident on a 2010 GB host, that ceiling does not apply, so **6.49 becomes answerable rather than merely unmet** |

The original question was whether the retired model's replacement is "as capable". Capability now
has an answer the operator accepts. **Speed does not yet** -- it has only ever been measured on a
machine that could not hold the model, which is a measurement of the machine.
