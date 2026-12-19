# DeepSeek-V4.1-Flash on ds4-rs-metal

Status: **ported and building** (2026-11-10). This is the first V4.1 landing in
the public `ds4-rs-metal` tree; it is a functional port with compile, contract,
type-policy and engram gates, not a speed claim.

## What V4.1 changes

DeepSeek-V4.1-Flash is a 748B-parameter MoE (16B active) and is far larger than
any Mac's memory. Two things make it different from the 86 GB V4-Flash path this
repo was built around:

1. **Hyper-connections + compressed-KV attention with an indexer**, at 40
   layers, implemented by the reference's own `dsv41.metal` kernels.
2. **Engram tables** — a hash-addressed n-gram memory on layers 1 and 14. The
   Q2-imatrix export stores two per-layer tables; the Unsloth UD-IQ1_S export
   stores one concatenated `per_layer_token_embd` table of 768,022,850
   IQ4_NL rows (144 B each, ~110.6 GB) and describes its own addressing through
   `deepseek41.ple.*` metadata.

## Model files

| Export | Size | Shape | Loader path |
|---|---:|---|---|
| `DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf` | 341 GB | one file | `V41DecodeRunner::open_single` |
| `DeepSeek-V4.1-Flash-1017-UD-IQ1_S` (5 shards) | 217 GB | split | `V41DecodeRunner::open_sharded` |

Both are served by the same `V41DecodeRunner` / `V41DecodeSession` surface the
server already drives; the architecture `deepseek41` is dispatched in
`ds4_server::backend::AnyRunner::open`.

## What was ported

- `crates/ds4_engine/src/engram.rs` — engram layout, hashing, E4M3/E8M0 and
  IQ4_NL row readers, sharded reader.
- `crates/ds4_engine/src/gguf.rs` — `deepseek41` type policy (`check_tensor_type_for_role`),
  `engram_table` role, IQ1_S/IQ4_NL support, and the V4.1 Q6_K/Q5_K/F32 per-role
  acceptances. IQ4_NL is now sized as 18 B per 32 values (it was 32 B).
- `crates/ds4_engine/src/glm5_stream.rs` — `ShardedGguf::paths()` /
  `shard_slices()` for the split model, and public Q5_K/Q6_K/IQ1_S dequant
  oracles.
- `crates/ds4_metal/src/v41_{gpu,bridge,step,runner,source}.rs` — the shape and
  weight contract, the reference-kernel bridge, the decode step, and the
  servable runner.
- `crates/ds4_metal/build.rs` — bakes the V4.1 bridge from
  `benchmarks/ds4_msl/upstream_v41` (antirez/ds4 `3ac9b79`, MIT; synced 2026-12-19 from `8db1d1d`) and tile-rs's
  emitted `benchmarks/ds4_msl/emitted_v41/v41.metal`.
- `crates/ds4_metal/src/quantized_experts.rs` — the multi-span `pread` registry
  needed by a sharded export, plus IQ1_S expert dequant.
- `crates/ds4_server` — `AnyRunner::Ds41`, `generate_ds41`, DeepSeek special
  tokens, and the sharded runner.

## Gates that pass

```sh
cargo check --workspace
cargo test -p ds4_engine --lib
cargo test -p ds4_metal --test v41_contract
cargo test -p ds4_metal --test v41_bridge_compiles
cargo test -p ds4_metal --test v41_metadata_vocabularies
cargo test -p ds4_metal --test v41_iq1s_passes_the_type_policy \
  # DS4_V41_IQ1S_DIR=/Volumes/Data/models-archive/DeepSeek-V4.1-Flash-1017-UD-IQ1_S
cargo test -p ds4_metal --test v41_iq1s_engram_layout \
  # same env; the UD-IQ1_S table reads itself and agrees with the Q2 donor
```

The engram gate exercises the real 110.6 GB table: `sum(primes) = 768,022,850`
equals the tensor's row count, layer 14 begins at row 384,006,168, and four real
(position, layer) rows decode at cosine ≥ 0.997 against the Q2 export (one row
off gives 0.0105).

## Measured (2026-11-10, debug build)

UD-IQ1_S shard set, 5 prompt tokens (`"The"`), 4 generated, greedy,
`DS4_SERVER_PROFILE=1`, through `bench/v41_served_bench.py`:

| process | run | prefill (5 tok) | engine step | end-to-end (4 tok) |
|---|---|---:|---:|---:|
| A | warm-up, 1 tok | — | — | 4.93 s |
| A | 1 | 1.07 s | 327 ms | 2.40 s |
| A | 2 | 1.17 s | 206 ms | 2.02 s |
| B | warm-up, 1 tok | — | — | 4.08 s |
| B | 1 | 1.21 s | 243 ms | 2.20 s |
| B | 2 | 1.24 s | 245 ms | 2.24 s |

A second pass with the **release** binary (`target/release/ds4-server`):

| process | run | prefill (5 tok) | engine step | end-to-end (4 tok) |
|---|---|---:|---:|---:|
| release | warm-up, 1 tok | — | — | 8.48 s |
| release | 1 | 0.94 s | 319 ms | 2.22 s |
| release | 2 | 0.95 s | 202.5 ms | 1.78 s |

So the warm-cache path is ~**4–5 tok/s decode** (202–245 ms/step) and
~**0.95–1.24 s prefill for 5 tokens**, in both debug and release builds.

A longer, warmed release run (16 generated tokens, `DS4_V41_WARMUP_TOKENS=16`):

| run | prefill (5 tok) | engine step | end-to-end (16 tok) |
|---|---:|---:|---:|
| warm-up, 16 tok | — | — | 4.57 s |
| 1 | 0.97 s | 188 ms | 4.00 s |
| 2 | 1.12 s | 195 ms | 4.28 s |

That is **~5.1–5.3 tok/s decode** when the expert/page cache is warm. It is not
the cold number: the first 16-token generation before that warm-up took
**50.1 s** (3.07 s/step), and the very first token after a load took **42.8 s**.
The spread is the cache, not run-to-run noise, so never quote the warm figure
without the cold one beside it.

This is not a comparison against another engine; the next step is repeated
whole-process runs and a prefill-length sweep, not a ranking.

The benchmark starts the server, waits for `listening on`, runs one warm-up and
two measured completions, and prints the engine's own `ds4-profile:` line for
each. Re-run with `DS4_V41_BIN=target/release/ds4-server` after a release build.

## FlashRSI campaign: served decode

The served KPI is pinned in `benchmarks/v41/` and measured by
`bench/v41_round.py`:

- protocol: 5-token prompt, greedy, 16 generated after three 16-token warm-ups,
  eight measured runs, median `step(engine)`;
- baseline: **5.146 tok/s**;
- target: **24.8 tok/s**, stock llama.cpp `7071ba3` on an M1 Ultra 128 GB
  (six-shard GSQ-RCO Coder IQ2_XXS export, `-ngl 99 --lazy-mode on -ub 512
  -np 4 -kvu -c 262144`, median of three warmed 128-token generations);
  the Coder export now runs **all 40 layers on GPU**: the IQ1_M and IQ2_XS
  pair/sum6 kernels pass their CPU gates, and one token takes **2.76 s**
  (~0.362 tok/s, output `"I"`), down from 65.9 s all-CPU and 18.9 s with ten
  CPU layers. The generated text matches the CPU fallback. This is still ~68x
  below 24.8. The top-k merge now lifts the 1024-score limit; three measured
  128-token generations at a 1019-token prompt give a median **183.93 ms/step
  = 5.437 tok/s**, with identical outputs. The gap to 24.8 is **4.56x**; prefill
  is ~190 s and the server is single-slot. The token boundary now runs
  `reset_cost`, so the output pool recycles (212 MB/step against 4.3 GB/step
  before). The census ranks attn_out ~70 ms, routed_moe ~63 ms, moe_slab
  ~46 ms and attn_project ~34 ms. On the Coder export, 80 cache slots gave a
  a 3-run median of 209.44 ms against the 72-slot 183.93 ms; 96 slots
  thrashes, prefetch measures 240 ms, and pool bucketing raised allocations.
  All were rejected. A grouped Q5_K/Q6_K attention-projection kernel also
  failed to beat the baseline: 187.75 ms median against 183.93 ms, so it was
  reverted. `pread_stats` is taken=2604, declined=0, so the slab is on the
  fast path. On the warm Coder path, `DS4_V41_SLAB_PREAD=0` (memcpy from the
  mapped pages) beat pread: three runs 176.61/152.69/180.76 ms, median
  176.61 ms in separate-server runs. The committed one-warm-up x3 harness
  at the 32768 default. The context-matched run (`--ctx 262144`, now the
  harness default) measured **239.36/206.79/175.30 ms, median 206.79 ms =
  4.836 tok/s**. The first rewrite PR (device index-cache mirror) then
  measured **171.71/225.76/179.96 ms, median 179.96 ms = 5.557 tok/s**, with
  identical output. The device raw-KV ring then gave
  **168.76/181.67/174.65 ms, median 174.65 ms = 5.726 tok/s**, also identical.
  A device-Q/KV-window step took the pinned 3x128 median to
  **165.81 ms = 6.031 tok/s**, outputs identical. A 64-slot recheck at 256K
  measured 176.17 ms median, so 72 slots stays. The
  post-mirror census is GPU 106.5 ms / host 68 ms; attn_out 73 ms, routed_moe
  67 ms, slab 55 ms, attn_project 37 ms. A 12-thread slab copy measured
  178.96 ms, so the 18-thread default stays. Pread remains the cold/UD
  default. The no-copy
  expert path serves a token but a 128-token generation did not finish in 10
  minutes (mmap page faults), so the copy stays. Q5_K at four rows per
  threadgroup measured 196.44 ms and was reverted. Widening the Q5_K kernel to
  four simdgroups changed the one-token output from `"I"` to `"letal"` and was
  reverted. At 256K context, pread measured 233.45 ms against the 206.79 ms
  memcpy median, so memcpy stays. The next work is cutting the top sites and then the
  four-slot/256K comparison; then two more
  runs for the x3 median and the 4-slot/256K protocol;
- latest: **6.754 tok/s** (8-run median) with the default 72-slot expert cache
  (~18.5 GiB) and output pool idle 128 / cap 1.5 GiB;
- 96 slots is 24.72 GiB and thrashes the page cache (6.0–9.35 s/token); 80 and
  76 also measured below 72, so 72 is the measured knee;
- `DS4_V41_EXPERT_CACHE=0` disables the cache, `48` is the cheaper ~15 GiB
  setting. The 64-slot median has run as high as 6.026 tok/s and as low as
  5.68, so the ledger stores the measured median rather than the best sample.

## Not yet done

- A full decode on a real V4.1 export: the Q2 file is 341 GB on USB and a token
  costs ~450 s there; the UD-IQ1_S set is ~110 GB of engram plus the backbone.
  One token through the **served** path now works: starting `ds4-server` on the
  UD-IQ1_S shard set, `/v1/models` answered `deepseek-v4`, and a
  `/v1/completions` request (`"The"`, 5 prompt tokens, 1 generated) returned
  `It` through the full HTTP + V4.1 engine path. The next gate is a served-rate
  measurement, not a speed claim before that.
- The optional `hc_attn_fn` / `hc_ffn_fn` roles are not yet in the type policy
  table; they load as `other` today. V4.1's Q6_K/Q5_K/F32/Q8_0/BF16 dense and
  expert types are covered.
- Nothing was changed in the per-token GPU schedule; the handover's next levers
  (host syncs, KV/index cache on device, expert cache sizing) remain open.

## Run

```sh
cargo build --release -p ds4_server --features metal
./target/release/ds4-server \
  --model /path/to/DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf \
  --port 8000
```

The served `model` id is derived from the file stem. For a sharded export, give
any shard (or its directory); `V41DecodeRunner` discovers the rest.

## Catch-up plan to 24.8

The pinned Coder harness is 196.6 ms/step (5.086 tok/s); 24.8 needs 40.3 ms,
a 4.9x cut. The census splits the step into attention output (~70 ms),
routed MoE (~63 ms), expert slab (~46 ms), attention projections (~34 ms),
and the rest (~15 ms), with about 146 command buffers and 2,300 dispatches a
token.

1. **Pin the reference comparison.** Run the same 1019+128 protocol with
   `-c 262144` and four-slot configuration; verify one warm-up + three runs.
   `ds4.c` is not usable on either available export: it rejects the GSQ-RCO
   and UD-IQ1_S engram encodings with the same unsupported-row message.
2. **Device-resident KV/index.** Move `raw_kv` and `index_cache` out of host
   memory so the layer loop stops paying the 40 host-charge boundaries.
   Target: 196 -> ~150 ms.
3. **Attention-output fusion.** One grouped dispatch for the eight
   `attn_output_a` groups, the output projection and the HC fold; the earlier
   grouped trial kept two-row/two-simdgroup occupancy and was neutral, so this
   needs a real fused kernel rather than a grid-dimension change.
   Target: 104 -> ~50 ms for attention output + projections.
4. **MoE scheduling.** Cut the 46 ms slab copy with a fused direct-read expert
   kernel or overlap it with the previous layer's GPU work. Target:
   109 -> ~55 ms for routed MoE + slab.
5. **Host/queue overlap.** Double-buffer command buffers and remove the
   per-stage waits that remain; target: another 1.3-1.5x.
6. **Prefill batching.** The 1019-token prefill is ~190 s because it walks
   1,019 decode steps; a batched prefill is required for usability, though it
   does not change the decode KPI.

Phases 2-4 plausibly land near 90-110 ms (9-11 tok/s); reaching 40 ms needs
phase 5 plus kernel-level parity with llama.cpp's hot matvec/attention
kernels, not another configuration knob.

### The GPU floor

The per-step census puts GPU busy at about **102 ms** and the measured step at
**206.8 ms**, so host/encode/drain is about **105 ms**. Deleting every host
boundary would cap the Coder at **~9.8 tok/s** — still 2.5x short of 24.8.

Reaching 40.3 ms therefore requires both:

- host/queue work near zero (phases 2 and 5), and
- roughly **2.5x less GPU kernel time** in the attention-output and routed-MoE
  paths (phases 3 and 4), i.e. a kernel rewrite, not a scheduling tweak.

This is the honest ceiling of the current kernel set. The 24.8 reference is a
mature llama.cpp kernel stack; the only other reference engine here, ds4.c,
cannot load either available V4.1 engram encoding.

### Rewrite first PR: keep the KV ring and index cache on the device

The first code change, before any attention-kernel rewrite, is to remove the two
host round trips that remain per layer:

1. **`raw_kv` ring.** `hc_mix_norm_then_project` already produces the KV row in a
   device buffer. Add a persistent `window` buffer per layer (128 × head_dim f32)
   and have the mix chain write the row at `pos % 128` with a blit inside its own
   command buffer. `AttentionDecode` gains `raw_kv_dev: &Buffer`; the host
   `Vec<f32>` is kept only when a step tap asks for it.
2. **`index_cache`.** The compressor already produces `ik` on the device; append
   it to a persistent per-owner `KeyCache` buffer instead of reading it to the
   host and re-uploading the whole cache in `indexer_score_one`. The host keeps
   only the row count.

Gate for the PR: the pinned `v41_coder_round.py --dry-run` output must stay
byte-identical at 3 × 128 tokens, and the median step must fall below 196 ms
(the same-run noise band is ±10 ms, so a smaller change is not claimable).
Everything else in the catch-up plan follows only after this gate.

### Next PR: device q/qr/norm and no-wait mix/project

The first mirror PR is complete (174.65 ms, 5.726 tok/s). The next host
boundary is `hc_mix_norm_then_project`: it reads `split`, `norm`, `qr`, `q`
and `kv` back and therefore waits once per layer.

The PR will:

1. return the Q buffer from the projection chain instead of reading it to the
   host; `AttentionDecode` gains `q_dev`, and the attention binds it.
2. encode the current KV row into the persistent window with a blit inside the
   mix chain, so the host `state.window` copy and `sync_window` are no longer
   needed.
3. when the layer is not an indexer source and no stage tap is active, commit
   the mix/project command buffer **without waiting** and return only device
   buffers. The attention's command buffer follows on the same queue; the
   first wait is the attention/output chain.
4. keep the host reads for indexer layers and for tests that request stage
   taps, behind an explicit `capture` flag.

Gate: the pinned 3 x 128 harness must stay byte-identical and the median step
must fall below 174.65 ms; otherwise roll back. The expected saving is the
32 non-indexer mix/project waits, roughly 10-25 ms.

**Attempt result (round 41).** Moving the split to the device made the
non-indexer `capture=false` path correct, but it was much slower:
243.02/211.92/243.03 ms (median 243.02, 4.115 tok/s) against 165.81 ms.
Encoding the next command buffer while the mix runs creates GPU bubbles, so the
change was reverted. An LFU expert-cache policy was also tried and rejected:
it changed the generated text on the first two runs and measured 285.26 ms
median. Plan-protected LRU measured 191.19 ms median; the original LRU stays.
Fusing the BF16 round into the Q5_K/Q6_K matvec was
also rejected at 178.74 ms; the separate round pass is cheaper. Expert prefetch
at 256K measured 182.13 ms and was rejected too. The original failure was:

```text
attn out + after: 0 split floats for a 24-wide row
```

The attention split is not tap-only: it is the gate row consumed by
`attention_output_then_after_attention` (and re-uploaded inside
`encode_hc_mix_norm`). The no-wait path therefore needs a device `split`
first: return `splitbuf` from the mix, add an optional device gates argument to
`encode_hc_mix_norm`, and pass the device split from the output chain. Until
that lands, `need_host` must stay true and the mix/project wait remains.

**Fused-path check (round 42).** The Coder export's HC mix tensors are F32:
`blk.N.hc_attn_fn` and `blk.N.hc_ffn_fn` are `[20480, 24]` F32 on every layer.
So the fused attention-output and project paths are genuinely active; the 73 ms
`attn_out_chain` is not an unfused fallback. The remaining cost is the active
kernels themselves, not a type gate.

**Overlap attempt (round 46).** Splitting the pair/sum6 submissions to hide the
llama.cpp's MoE cache uses a hybrid design: ClassLRU/CRF slots for the cached
experts, misses computed from the host, and the two outputs added. Porting the
policy alone (plan-protected CRF, 128-token half-life) gave identical output but
196.65 ms median against 165.81 ms; it was reverted. The important part is the
hybrid hit/miss split, not the policy. The caller-owned pair/sum6 split with a
deferred down copy was implemented and measured: 223.11 ms median, 4.482 tok/s,
against 165.81 ms. The extra wait and GPU bubbles cost more than the overlap;
reverted. The single command buffer stays. ROUTED_NR0 4->8 for the routed
pair/sum6 kernels was rejected on correctness: the one-token probe returned '-'. The down-tensor copy was tried inside
`encode_routed_moe`, which receives a
borrowed command buffer and must not commit it; committing there and again in
`routed_moe_ids` aborts with `commit an already committed command buffer`.
Reverted. The overlap has to be owned by the caller, which means two command
buffers around `encode_routed_moe` and a deferred down copy in `routed_moe_ids`
-- the next mechanism, not a local edit.

**tile-rs applicability (round 50).** `tile doctor` recognises this box as an
Apple M1 Ultra / `apple-gpu` with the `msl` target measured here. But
`tile -i -f msl benchmarks/ds4_msl/emitted_v41/v41.metal` reports every kernel
as `[0 ops]`, `tile plan: not computable (no declared extent)`, and
`bounds (n/a): UNKNOWN`. The MSL profile is a text scan, and the optimizer
operates on the tile DSL/MLIR, not on hand-written Metal. So tile-rs cannot
profile or optimize the existing V4.1 kernels as they stand. Using it would
require porting the Q5_K / IQ1_M / IQ2_XS dequant-matvec kernels into the tile
DSL first; that is a hand-written kernel project, not a `tile -O4` run. The
attention-output and routed-MoE rewrite therefore stays hand-written MSL.

**Reference re-measured: 24.8 is per-request (round 51).** The reference engine
was still serving the same six-shard Coder export on `127.0.0.1:8017` (build
`b1-7071ba3`, `total_slots=4`, `-np 4 -kvu -c 262144`), so the ambiguous 24.8
was re-measured read-only instead of argued about. Three warmed single
128-token generations at a 1015-token prompt gave **23.93 / 23.33 / 23.75
tok/s** (median 23.75), byte-identical output, against **36 tok/s** warm
prefill. 24.8 is therefore a **per-request** rate: the campaign's original
reading was right, and the single-slot 6.031 is a genuine 4.11x gap (3.94x
against the re-measure), not a protocol artefact.

The same server measured **four concurrent 128-token generations** at
**17.5 tok/s end-to-end** (512 tokens in 29.25 s, including 15.5 s of batched
prefill). Per-slot decode fell to **9.27 tok/s** each (one slot finished at
5.9), so batching four rows costs llama.cpp ~2.6x a single step and buys only
**1.56x aggregate**, not 4x. The four-slot target for this engine's reader is
17.5 tok/s end-to-end, and prefill plus per-token kernel cost dominate it.
Both readings are in `flashrsi/campaign.json`; feedback F2 is resolved.

**Kernel census on the Coder export (round 52).** `DS4_V41_CB_CENSUS=1` on
`v41_decode_step_runs` with `DS4_V41_IQ1S_DIR=/Volumes/Data/coder/IQ2_XXS`
prints the per-site and per-kernel census for a warm chained position (the
production path, 146 command buffers):

```text
step         206 ms wall   GPU 104   encode 53   drain 44   upload 11
            146 command buffers, 2969 dispatches, 1.12 GiB uploaded
attn_out_chain   63.9 ms wall   41.0 ms GPU   1516 disp
routed_moe       56.1 ms wall   37.2 ms GPU    560 disp
attn_project     32.9 ms wall   18.5 ms GPU    800 disp
moe_slab         37   ms host    0.78 GB at 23.7 GB/s
kernels      bf16_linear 784 (26.4%, 8.4 tg/disp)
             q5_K matvec  523 (17.6%, 1153 tg/disp)
             rms_norm_mul 163, mul_mv_f32 143, rope 130
```

The *unfused* arm prices the attention-output stage on its own: 24.0 ms GPU
for 480 dispatches (rope + the eight grouped Q5_K matvecs + the B
projection), with attention separate at 8.3 ms. So of the chained site's
41 ms, roughly **24 ms is the low-rank output matvec** and ~17 ms is the
attention folded into the same command buffer.

That 24 ms moves **~2.07 GB of Q5_K weight per token**: `attn_output_a` is
Q5_K `[4096, 8192]` (8 groups x 1024 rows) and `attn_output_b` is Q5_K
`[8192, 5120]`, both 40 layers at 176/256 bytes. That is **~86 GB/s** on a
device that streams ~800 GB/s, so the site is not bandwidth-bound. The same
reading holds at the other sites: `attn_project` moves 1.15 GB of Q5_K
`attn_q_b` `[1280, 32768]` in 18.5 ms (~62 GB/s) and `routed_moe` moves
0.78 GB of expert slab in 37 ms (~21 GB/s). Every Q5_K matvec in the token
runs at 20-90 GB/s. The same `ds4_laguna_q5_K_matvec_f32` is 523 of the token's
dispatches and the bulk of `routed_moe`'s 37 ms, so it is the one kernel to
rewrite, not an NR0 knob.

Priced and rejected: sharing one compute encoder per stage. The dispatch
floor test measures `per_encoder` 5.65 us against `one_encoder` 5.34 us at
1200 dispatches, so the whole saving is ~0.9 ms a token. The 53 ms encode
column is per-dispatch work and argument marshalling, not encoder
creation.

Feedback F4: forcing `PHASE_ATTN_OUT` off (the unfused fallback) changes the
4-token argmax from `[7743,430,24,61]` to `[201,16,16,223]` on this export.
The production path is the chained one; the fallback is not equivalent and
`DS4_V41_FUSED_ATTN_OUT=0` should not be trusted on a K-quant export.

**The Q5_K matvec, priced in isolation (round 53).** `tests/v41_q5k_microbench.rs`
runs `ds4_laguna_q5_K_matvec_f32` on synthetic Q5_K buffers of the model's own
shapes, so nothing can page-fault. It streams at **62-102 GB/s** -- the same
rate the census inferred from the real site -- on a device that streams ~800
GB/s. The site is the kernel, not the mapping.

Two knob-shaped candidates were priced and rejected in the same harness:
`NSG=4` (four simdgroups a threadgroup) measured 56-90 GB/s, and `NR0=4`
(four rows a simdgroup) 55.8-100 GB/s against 62-102 for the shipped kernel.
Neither is a lever, and neither ships.

What did move: the eight per-group dispatches are eight separate launches of a
1024-row matvec, and the same total rows in ONE dispatch stream faster. A
grouped kernel (`ds4_laguna_q5_K_matvec_grouped_f32`) derives
`group = row0 / rank` and reads that group's slice of the input; the dequant
and the per-row sum are the ungrouped kernel's. Measured against the eight
dispatches on the same weights and input: **0 of 8192 rows differ**, 0.62 ms ->
0.44 ms a layer (1.41x), and 280 fewer dispatches a token.

The per-dispatch wait is visible in the same harness: a 1024-row dispatch whose
kernel takes 0.04 ms costs 0.30 ms when it commits and waits. That is the
census's `drain 44 ms` column, and it is why dispatch count and kernel rate are
priced together.

**Grouped Q5_K matvec ships; the absolute gate does not reproduce (round 54).**
The eight per-group dispatches are now one
(`ds4_laguna_q5_K_matvec_grouped_f32`, gated by `DS4_V41_GROUPED_Q5K=0` for an
A/B and by `rank % 4 == 0`). A same-session A/B on the pinned 3 x 128 protocol,
identical text in every run:

```text
grouped (one dispatch)  177.55 / 178.02 / 177.94 ms   median 177.94 = 5.620 tok/s
loop    (eight)         187.59 / 221.70 / 206.46 ms   median 206.46 = 4.844 tok/s
```

The grouped arm is faster in every run, by 14% on the medians, and the text is
byte-identical. It still does **not** beat the stored 165.81 ms, so by the
campaign's rule it does not overwrite `coder_kpi`: the ledger stays at 6.031.

The reason is the environment, not the kernel. The reference llama-server from
the measurement round is still resident (`PID 78866`, `-ngl 99`, the same
182.7 GB export, `:8017`) and wires **78.2 GiB** on a 128 GiB machine; with our
own ~20.8 GiB expert cache the run put wired at **107 GiB**, free at 3.3 GiB.
The stored 165.81 was measured with no server resident (the handoff says none
was left running). Every absolute number taken since is therefore 10-25% slow
and noisy, and the prefill grew from 164 s to 180-194 s.

The A/B is still valid because both arms ran under the same pressure, which is
what makes 177.94 vs 206.46 attributable to the kernel. Absolute claims are
not, until the reference server is stopped or the campaign is measured on a
free machine. Feedback F5 records this.

**What the Q5_K dequant costs, and the gate it runs into (round 55).** A
load-only variant of the same kernel (same bytes, the arithmetic replaced by an
integer sum; `tests/v41_q5k_microbench.rs` prices it, and no production path may
call it) separates loads from math at the fused 4096x8192 shape:

```text
real       44.0 GB/s   0.525 ms/dispatch (per_cb)
load-only  59.2 GB/s   0.389 ms/dispatch
```

Both carry the ~0.30 ms commit-and-wait, so the device-side figures are about
**0.22 ms (104 GB/s) for the real kernel and 0.09 ms (~255 GB/s) for the
loads**. The dequant arithmetic is therefore ~60% of the kernel's device time,
and the load path alone tops out near 255 GB/s, not the device's 800: this is a
small-dispatch, one-row-a-simdgroup matvec, and its ceiling is its shape.

The next mechanism is therefore llama.cpp's: quantise the activation row once
to Q8_0 and do an integer dot against Q5_K, which removes most of the per-weight
multiply/subtract. That changes rounding, so it runs into the campaign gate:
**byte-identical output**, which every previous kernel rewrite that changed
rounding has failed (NR0=8, the four-simdgroup Q5_K). A 2x kernel that shifts
one argmax in 128 tokens is rejected by the current contract, and that is the
correct behaviour while byte-identity *is* the contract: the gate exists so a
speed claim cannot quietly change the answer. The open question is whether
byte-identity should remain the gate for a kernel-class change. That is the
campaign owner's decision, recorded here rather than silently relaxed.

**llama.cpp's q5_K algebra, and the text gate survives it (round 56).** The
naive kernel applies the block scale per weight and recomputes the min term for
every row. llama.cpp hoists both: `dmin * sm * sum(y)` with `sum(y)` shared
across a block's rows, and `scale * sum(q*y)` instead of `sum((scale*q - min)*y)`.
Porting that structure gives, in `tests/v41_q5k_microbench.rs` on the grouped
4096x8192 shape:

```text
eight shipped dispatches  35.2 GB/s  0.656 ms
one fast dispatch         66.3 GB/s  0.348 ms   = 1.88x, max rel 3.2e-7
```

The pre-grouped comparison is 1.53x at the same shape, so the algebra, not the
grouping, is the larger half. On the pinned 3 x 128 protocol the fast kernel
measured **182.44 / 171.12 / 166.89 ms, median 171.12 = 5.844 tok/s**, against
177.94 for the grouped-but-naive kernel and 206.46 for the eight-dispatch loop
in the same (memory-loaded) session. **All three arms produced byte-identical
text in all three runs** -- the 3e-7 rounding difference does not move a token --
so the campaign's text gate does not reject the algebra change.

Two structural fixes came with it. The hand-written kernels now live in
`benchmarks/ds4_msl/handwritten_v41/v41_ext.metal`, concatenated by `build.rs`
after the tile-rs emitted source, because `emitted_v41/v41.metal` is generated
and says DO NOT EDIT; a kernel added there was lost on the next regeneration.
And the fast kernel carries the group index (`rank`), so the eight-dispatch
loop and the one-dispatch path share one implementation.

The absolute number is still above the stored 165.81, so `coder_kpi` stays at
6.031: the resident reference server (F5) is still the reason, not the kernel.

**Banked: 6.031 -> 6.246 tok/s (round 57).** The fast algebra was extended from
the grouped attention-output path to every plain Q5_K matvec
(`encode_matmul_qk`, used by `attn_q_b` and the `attn_output_b` projection):
same layout, same row mapping, `rank = out_dim` so the grouped kernel's group
offset is zero. Two independent pinned rounds, both byte-identical to the
stored fixture:

```text
round A  159.98 / 174.09 / 157.85   median 159.98 = 6.251 tok/s   (dry run)
round B  160.11 / 157.56 / 161.82   median 160.11 = 6.246 tok/s   (ledger)
```

`coder_kpi` is now **6.246 tok/s at 160.11 ms/step**, down from 165.81 ms.
This was measured with the resident reference server still holding 78 GiB
(F5), so it is a lower bound on the free-machine figure: the eight-dispatch
loop measured 206.46 ms in the same conditions.

The reader gained the guard the campaign README already promised: a round
slower than the stored median by more than 2% now prints `REJECT` and does not
overwrite the ledger (`--accept` overrides after a protocol change). Before
this, `v41_coder_round.py` wrote whatever it measured, so a noisy round could
have replaced a better number.

**Census after the algebra change (round 58).** Same harness, same warm
position; the step fell from 206 ms to 189 ms and GPU busy from 104 ms to
**78 ms**, with the dispatch count 2969 -> 2689 and the q5_K matvec 523 -> 243
dispatches (`fast`, 2482 tg/disp):

```text
site             wall     GPU    before (wall/GPU)
attn_out_chain   41.0    19.6     63.9 / 41.0
attn_project     26.4    11.7     32.9 / 18.5
routed_moe       42.0    22.6     56.1 / 37.2
moe_slab (host)  36      0.79 GB at 21.9 GB/s
step             189 ms  encode 56  drain 48  upload 11
```

The shape of the problem has changed: **host is now the majority** -- encode 56
plus drain 48 plus upload 11 against 78 ms of GPU. The top dispatch population
is `kernel_dsv41_bf16_linear` (784, 29.2%, 8.4 threadgroups a dispatch), the HC
mix/expand path; the top site is `routed_moe` at 22.6 ms GPU plus its slab.

An NSG=4 variant of the fast kernel was priced and **rejected**: 61.2 against
55.4 GB/s grouped and 72.7 against 68.3 plain, inside the 55-66 GB/s run-to-run
spread. Not a lever, and it does not ship.

**Four-slot KPI re-measured, and corrected (round 59).** After the fast algebra
the four concurrent slots decode faster, but the serving rate is still
prefill-bound:

```text
per-slot decode   5.107 -> 5.913 tok/s (+16%)
aggregate decode  5.843 tok/s  (equals per-slot: the worker still serialises)
serving           0.664 tok/s end-to-end, 770.9 s for 512 tokens
                  4/4 slots byte-identical, sha b3d28506 (same as before)
```

The previous entry said 0.739 and was **wrong**: that figure ran from the first
*chunk* to the last response, not from the first request sent, so it excluded
the first prefill. 0.664 is end-to-end and is what the reference's 17.5 means.
The comparison is now like-for-like, and ~708 of the 770.9 s is four prefills.

The expert-slab prefetch was examined and does not work as a lookahead: the
selection for a layer comes from that layer's own router, which the host reads
after the attention-output command buffer, so there is no next-layer expert set
to copy while the GPU runs. The slab is serial by construction, not by a missing
overlap.

**The served path has its own census now (round 61).** Every census in this
campaign came from the decode-step test, and the test's step is 189 ms against
the server's 159; optimising the test's attribution is not the same as
optimising the server's. `DS4_V41_CB_CENSUS=1` now makes the server print one
line per token from the same counters (`V41Bridge::census_summary`):

```text
tok16: 159.4 ms step, 146 cbs + 40 host charges, 2689 dispatches,
       GPU 77.6 ms, encode 30.7, drain 45.4, up 10.6 (0.59 GiB)
  routed_moe         31.8 ms GPU   48.3 ms wall   560 disp
  attn_out_chain     26.1 ms GPU   49.0 ms wall  1236 disp
  attn_project       15.4 ms GPU   29.8 ms wall   800 disp
```

Two corrections follow. The test's **encode** column (56 ms) is inflated: in
the server it is **30.7 ms**, so about 25 ms of the test's host attribution was
the census machinery itself. And the site ranking changes: `routed_moe` is the
top site in production at **31.8 ms GPU**, ahead of `attn_out_chain` at 26.1.
The host/GPU split in the served process is 30.7 encode + 45.4 drain + 10.6
upload against 77.6 of GPU, i.e. 49% device and 51% host, with the drain
accounted for by 146 submissions at ~0.31 ms each.

**What the drain actually is (round 62).** The served census charges 45.4 ms a
token to `drain`, and 146 submissions made that look like a 0.31 ms fixed tax
per submission. It is not: an EMPTY command buffer's commit-and-wait costs
**0.024 ms** (200 of them, commit-only 0.008 ms). A command buffer with real
work at production shape costs ~0.30 ms of wait over its GPU time in the same
harness. So the drain is **completion latency per waited submission**, not a
fixed submit price, and it scales with the number of waits rather than the
number of buffers alone.

That keeps the merge lever alive but bounds it: collapsing the three per-layer
sites (120 of the 146 buffers) to one would remove ~80 waits, i.e. up to ~24 ms
if the per-wait cost holds -- which is exactly the device-split work the handoff
names, and exactly the change that measured 243 ms when it was tried with the
wait removed. The ordering that has not been tried is: land the device split
alone (no wait removed, text-gated), prove it neutral, and only then remove the
wait.

**The device split landed; deleting the wait does not pay (round 63).** The
split the output chain's HC sum reads is now a device buffer
(`HcProject::split_dev`), and `encode_hc_expand`/`encode_hc_mix_norm` take it
directly; the host vector exists only for taps and for the compressor. That
alone was text-identical and timing-neutral (163.16 ms against 160.11, inside
the 151-177 run spread).

Then the wait was dropped where no host consumer reads the split (the 32
layers that are not index sources, keeping it on 2/8/14/20 and 24/28/32/36):
**160.17 ms against 160.11**. Neutral. The idle a wait removes does not
disappear, it moves to the next wait, because at those points the pipeline is
encode-bound rather than wait-bound. So the 45.4 ms `drain` column is not
recoverable by deleting waits one at a time; it is recoverable by issuing fewer
dispatches or encoding them faster. The wait stays, the device split stays (it
removes one upload a layer), and the "fewer waits" line is closed.

**The noise band is wider than the changes (round 64).** Re-running the pinned
protocol on the final tree gave **169.51 / 150.04 / 167.39 ms, median 167.39 =
5.974 tok/s**, against the ledger's 160.11 (6.246). Nothing changed in the
kernel between those runs except the gates-source plumbing that the previous
round measured as neutral. Across the last six pinned rounds the three-run
median has ranged **150-177 ms** while the underlying configuration moved by
less than 3%.

That has two consequences. The ledger's 160.11 is the best *measured* median
and the contract keeps it (a slower round is rejected), but it is a favourable
sample, not a reproducible one. And any future change smaller than ~5% cannot
be verified on this machine: the run-to-run spread is larger than the effect.
Feedback F5 -- the resident reference server holding 78 GiB -- is the leading
candidate, since every absolute number taken while it runs sits in this band.

**F5 stopped by the owner, and the machine got colder (round 65).** The
resident reference server (PID 78866) was stopped with the owner's approval:
wired fell 78.3 -> 3.3 GiB and `:8017` was free. The next two pinned rounds
were **worse**, not better:

```text
first run after the stop   191.65 / 257.08 / 176.22   median 191.65  (rejected)
second run                 199.82 / 192.14 / 210.41   median 199.82  (rejected)
prefill                    190-203 s   (was 164-180 s with the old server resident)
```

The reason is the page cache, not the kernel. The old server had warmed
~78 GiB of THIS model in unified memory; stopping it dropped those pages, and
our own 22 GiB working set did not re-warm across the two rounds. A new
llama-server (PID 24908, same command) also appeared after the stop and is
idle at 3.3 GiB wired, so something outside this session restarted it.

The lesson is uncomfortable but concrete: **the 160.11 ms ledger figure was
measured with the model's pages hot, and the campaign cannot assume that state
after a restart.** A clean gate needs run-to-run warmth first (or the model on
fast storage), not just freed memory. Both rounds were rejected by the reader's
guard, so the ledger is unchanged; no code changed in either.

**Prefix reuse works: four-slot serving 0.664 -> 4.363 tok/s (round 67).** The
four-slot reader sends the same 1019-token prompt to four slots, and 708 of its
771 s was four prefills. A one-entry prefilled-session cache
(`DS4_V41_PREFIX_CACHE=1`) now lets the three repeats after the first adopt the
snapshot instead of walking the prompt:

```text
                 before        with prefix reuse
batch wall       770.9 s       117.3 s
serving          0.664 tok/s   4.363 tok/s
per-slot decode  5.107         4.529
output           4/4 identical b3d28506   same
```

Two things had to be right, and the first attempt got the output wrong in a way
that was deterministic and plausible -- all four slots agreed with each other
and disagreed with the fixture. `V41State` is host Vecs, so the state clone was
easy, and the engram is replayed through the same tokens. But the **host rings
are not the live KV state**: after the first step the mix chain blits each new
row into the device ring, and that ring is only 128 rows deep. A session that
decodes even one token overwrites the prefix's oldest rows, so
`window_snapshot`/`window_restore` copy the 40 device rings (10.5 MB) and write
them back on adopt. With that, the reused output is byte-identical to the
prefilled one.

This is a serving feature and the comparison must say so: the reference's 17.5
was measured with llama.cpp `cache_prompt` OFF, so 4.363 is not a replay of
their run. The like-for-like no-reuse number is 0.664. The first request still
pays the full prefill; a prefix cache changes repeats, not cold starts.

**Shared-prefix extension does not trigger, and the reason is the template
(round 68).** The cache now adopts when the cached sequence is a token-prefix
and prefills only the tail. Tested with `A` (1019 tokens) then `A + tail`: the
second request logged

```text
ds4-kvstats: prompt=1052 prev=1019 common=1017 reusable=96.7% would_prefill=35 diverged
```

`A` is not a token-prefix of `A + tail`: the chat template appends its
terminator to `A`, so at positions 1017-1018 `A`'s sequence ends and
`A + tail`'s continues. The cache therefore did not hit, the request prefilled
in full, and its 16 tokens were **identical** to the cache-off run -- a correct
fallback, and a measured no-op.

The fix is not in the cache check but in where the snapshot is taken: split the
built prompt at `len(full) - len(template_suffix)`, cache on the CONTENT
tokens, snapshot after prefilling prefix+content (before the suffix), and on a
hit adopt there and prefill `tail + suffix`. That needs the generator to derive
the suffix length from the template itself rather than assume a fixed string.
Exact-prompt repeats -- the four-slot case that was banked -- are unaffected.

**Template-aware prefix reuse: A -> A+tail goes 218 s -> 8.4 s (round 69).** The
cache now keys on the prompt WITHOUT the chat template's closing
`[assistant, think_*]` pair and snapshots before it, keeping a second full
snapshot for exact repeats. Derived from the builder itself, and guarded: if
the last two tokens are not that pair, the cache degrades to exact-repeat
only rather than cutting at a wrong boundary.

```text
A then A+tail, 16 generated       wall      prefill
cache off                        218.08 s   1052 tokens
cache on                          8.36 s   adopted 1017, prefilled 35
output                           identical in both
```

Four-slot exact repeats also improved as the machine's cache warmed, and are
now measured at **6.188 tok/s over 82.7 s, 4/4 byte-identical** (0.664 with no
reuse). Note what that number is: four decodes of ~20 s each, serialised --
per-slot 6.544, aggregate 6.401. The prefills are gone; the remaining four-slot
gap is concurrency, not caching.

One harness defect fixed on the way: `v41_slots.py` wrote its own simpler
`cluster_kpi` and silently dropped the annotated fields (`serving_tok_s`,
`prefix_cache`, `batch_wall_s`, the reference block) on the next run. It now
writes the full schema itself.

**The machine recovered, and the single-slot KPI followed (round 70).** With the
same binary and no code change, the pinned round measured
**252.44 / 157.25 / 152.77 ms, median 157.25 = 6.359 tok/s**, and prefill fell
back to 157-160 s from the 184-224 s of the post-stop rounds. `coder_kpi` moved
6.246 -> **6.359**. That is the environment returning, not the kernel: the
four-slot per-slot rate had already shown 6.54 tok/s (152.8 ms/step), which is
what prompted the re-gate.

The reader now records `prefill_ms_median` too. It had been writing `step_ms`
and leaving `prefill_ms_median` at a value from an earlier harness, so the
ledger's prefill figure was stale by two protocols.

**96-slot expert cache is viable again, and faster -- but it is a protocol
change (round 71).** With the reference server idle and ~33 GiB free, the
configuration that once thrashed ("a 128-token run did not finish in 10
minutes") now completes and measures faster:

```text
96 slots   151.70 / 162.55 / 148.32   median 151.70 = 6.592 tok/s
72 slots   159.35 / 163.80 / 163.78   median 163.78 = 6.106 tok/s   (control, same session)
```

That is 7.4% on the medians, in the expected direction, against a run-to-run
spread that has covered 150-200 ms today. It is recorded as a candidate and
**not adopted**: the 72-slot cache is part of the pinned protocol, changing it
closes this campaign, and 24.7 GiB is exactly the state that thrashed when the
machine was 78 GiB busier. If the owner wants it, it is a new campaign with the
cache size in its protocol, not an edit to this one.

**Served census on the recovered machine, and the n_tokens scope (round 72).**
Steady state at a 5-token prompt now reads:

```text
125.2 ms step, GPU 48.6, encode 27.4, drain 44.0, up 9.6
routed_moe 18.4 GPU / 33.3 wall    attn_out_chain 17.1 / 39.1    attn_project 10.7 / 24.2
```

The GPU column has halved since the 78 ms reading, and **drain is now the
largest single component** (44 ms against 48.6 of GPU). The site ranking is
unchanged, and the earlier experiment that removed waits one at a time says that
column is not recoverable that way.

`docs/V41_NTOKEN_SCOPE.md` writes the `n_tokens = 2` slice down file by file:
the kernels already take a token count, so what is single-row is everything
that shapes a buffer on the host -- the HC mix/norm/expand encoders first, then
the project and output chains, with attention staying one dispatch per sequence
and the MoE unable to batch until the expert cache moves. Its prize estimate is
concrete: if the two dense sites amortise at B=2, roughly **14 ms of GPU per
pair of tokens**, with the MoE and the drain unchanged.

**The n_tokens slice is a kernel refactor, not a host change (round 73).**
Reading `encode_hc_mix_norm` to add the rows axis showed what the scope doc
understated: every stage in the HC chain hardcodes one row, and each one is a
different struct -- `HcWeightedSumArgs { n_tokens: 1 }`, a sinkhorn dispatch of
ONE threadgroup and ONE thread, `NormArgs` over `hc_values`, and a matvec whose
`MatvecArgs` carries no token count. A rows axis therefore means touching four
kernels and their argument structs, then the project and output chains, before
the first measurement -- and the measured prize for the dense half is ~14 ms of
GPU per pair of tokens, with the MoE and drain unchanged.

That is a rewrite, not an iteration. It is left in `docs/V41_NTOKEN_SCOPE.md`
as the plan it is, and this campaign's remaining choice is the one the numbers
actually support: whether to adopt the 96-slot expert cache (7.4% in a
same-session A/B) as a protocol change.

**Protocol amended to 96 slots; the absolute number could not follow (round
74).** With the owner's approval the pinned protocol now uses a 96-slot expert
cache, pinned in both readers. Two same-session A/B pairs both favour it:

```text
pair 1   96: 151.70 ms   72: 163.78 ms   (-7.4%)
pair 2   96: 173.92 ms   72: 187.08 ms   (-7.0%)
```

The second pair was run because the first 96-slot bank attempt was REJECTED by
the reader's guard at **173.92 ms** against the stored 157.25. That is the
machine moving, not the cache: the 72-slot control run immediately after also
measured 187.08 ms, and prefill had gone back up to 176-177 s from 157-160 s.
The direction of the cache change replicates; the absolute figure does not,
because the machine is in a slow phase.

`coder_kpi` therefore stays at **6.359 / 157.25 ms**, a 72-slot sample, and the
contract records that. The 96-slot protocol's best measured sample is 151.70 ms
(6.592, dry-run); re-baselining needs a round taken in a fast phase, not another
`--accept` over a slow one.

**A paired A/B mode, and a strict guard (round 75).** The machine now swings
10-20% between half-hours, which is wider than most of this campaign's changes,
so `v41_coder_round.py` grew a `--ab KEY=VALUE` mode: it runs the same protocol
twice -- base, then the override -- prints both medians and the delta, and never
touches the ledger. The first use, one run an arm during a slow phase:

```text
ab: base (96 slots) 183.01 ms (5.464 tok/s) vs DS4_V41_EXPERT_CACHE=72
    191.27 ms (5.228 tok/s): +4.51% (override slower)
```

That is a third independent pair favouring 96 slots, still in the slow phase
(prefill 195-197 s). The ledger guard was also made strict: a round slower than
the stored median is rejected outright, with no 2% band. The band had let a
slowed machine replace a good sample, which is the opposite of "the ledger is
the best measured".

`coder_kpi` remains **6.359 / 157.25 ms** (a 72-slot sample). The 96-slot
re-baseline attempts were rejected at 173.92 and 186.14 ms; the 96-slot best
measured is still 151.70 ms from a fast phase.

**The slow phase is the machine, not the cache -- and a reuse regression test
(round 76).** Four 96-slot attempts in a row were rejected (173.92, 186.14,
188.47 ms) with prefill at 189-196 s. The control that settles the cause:

```text
96 slots   188.47 ms   prefill 189-190 s
72 slots   189.20 ms   prefill 186-191 s
```

Identical within noise. The 96-slot advantage appears only in a fast phase
(151.70 vs 163.78), so it is conditional on the machine's memory state, not a
constant win -- and it is not the cause of the slow prefill.

`tests/v41_prefix_rings.rs` now covers the mechanism that made prefix reuse
correct: write distinct rings into two layers, snapshot, clobber them, restore,
and compare bits. It runs without the model (2.4 s) and would have caught the
first version's deterministic-but-wrong output, where every slot agreed with
every other and none matched the fixture.

**The prefix selftest found a real bug (round 77).** `bench/v41_prefix_selftest.py`
runs three cases twice -- cache off, cache on -- and compares byte for byte:
repeat (A then A), extend (A then A+tail), different (A then C, which must not
reuse). On its first run it failed on `extend`:

```text
deepseek-v4.1 prefix reuse: prefill snapshot: pos 259 for 257 tokens
```

The cause: after a FULL-snapshot adoption the session is already at the end of
the prompt, and the code still took a content snapshot there -- pairing this
prompt's 257 content tokens with position 259. The next extension adopted it and
failed its `pos == tokens` check. It is exactly the repeat-then-extend sequence
an agent produces, and the four-slot harness never hit it because it only
repeats. The snapshot is now taken only when the session is AT the content
boundary.

With that fixed, all three cases are byte-identical with the cache on and off.
The suite runs in about eight minutes with a 400-token prompt and is the
regression gate the reuse feature was missing.

**The four-slot repeat rule is enforced by a script now (round 78).**
`v41_prefix_selftest.py --slots` runs two four-slot batches with the cache on
and requires each batch to be identical across its four slots AND to match the
pinned fixture sha, and the two batches to agree with each other:

```text
batch 1: 5.707 tok/s, identical across slots True, sha b3d28506 -> ok
batch 2: 5.546 tok/s, identical across slots True, sha b3d28506 -> ok
```

Both pass. The rate is lower than the banked 6.188 because the machine is still
in the slow phase (prefill 186-196 s); the ledger keeps the best measured, and
the repeat requirement is no longer a hand check.

**A 3-minute phase probe and a census regression gate (round 79).** Two
instruments, both gate-free:

- `v41_coder_round.py --probe` runs one warm-up prefill and reports the phase
  (fast under 175 s, slow above). It costs ~3.5 min against 13 for a round that
  would be rejected anyway. First use: **194.5 s, slow phase**.
- `v41_census_check.py` compares the served census against
  `benchmarks/v41/census_baseline.json` on the invariants that must not drift
  silently -- command buffers, host charges, dispatch count, and the set of top
  three sites by GPU. Times are deliberately not gated, because they swing with
  the machine. It passed: `146 cbs, 2689 dispatches, top [routed_moe,
  attn_out_chain, attn_project]`.

The census run itself is a useful reminder of how fast the machine changes: the
probe before it measured a 194.5 s prefill, and the census ten minutes later
measured a 156.5 ms step with 76.9 ms of GPU. Neither is a code change; that is
why the campaign now gates structure and records phase.

**The BF16 round rides in the q5_K epilogue: 2689 -> 2447 dispatches (round
80).** `ds4_laguna_q5_K_matvec_fast_r_f32` is the fast kernel with
`kernel_dsv41_bf16_linear`'s exact round-to-nearest-even in its store, so every
Q5_K matvec that asked for `round` no longer needs a second dispatch. The plain
and grouped paths both pick the rounding variant and skip `encode_bf16`.

```text
before  146 cbs, 2689 dispatches
after   146 cbs, 2447 dispatches   (-242, -9.0%)
text    3/3 byte-identical to the pinned fixture (and to three earlier runs)
```

The dropped dispatches were cheap on the GPU (77.6 ms before and after); their
cost was encode, and the census gate records the structural change with
`--update` rather than letting it drift silently. The timing benefit cannot be
read in this slow phase, so `coder_kpi` stays at 6.359 and the change waits for
a fast round.

**After the fusion: what the dispatch population looks like (round 81).** The
decode-step census on the same tree, at a warm position:

```text
2447 dispatches, 146 cbs
kernel_dsv41_bf16_linear      542 (22.1%, 7.9 tg/dispatch)   was 784 before the fusion
kernel_rms_norm_mul_f32_4     163 ( 6.7%)
kernel_mul_mv_f32_f32_4       143 ( 5.8%)
kernel_dsv41_rope             130 ( 5.3%)
hc_weighted_sum / expand / sinkhorn   81 + 80 + 80
kernel_mul_mv_q8_0_f32         80 ( 3.3%)
```

The fusion removed exactly the 242 predicted and left the rounding passes as the
largest population. At ~12 us of encode a dispatch, the whole remaining 542 is
worth at most ~6.5 ms (4%), and each further fusion needs a rounded copy of an
UPSTREAM kernel (F32, Q8_0) rather than one of ours. Recorded, not started: the
next round is better spent banking the 242-dispatch win when the machine is
fast, rather than chasing 1-2 ms in a phase where the median moves 20%.

**A kernel-granular census gate (round 82).** The site census says where time
goes; `bench/v41_kernel_census.py` says which kernels the token is made of, and
is the check a fusion must move. It runs the decode-step harness with
`DS4_V41_CB_CENSUS=1` and compares per-kernel dispatch counts against
`benchmarks/v41/kernel_baseline.json`:

```text
kernel census matches: 2440 dispatches over 20 kernels
```

Two runs agree exactly, so the gate is stable at fixed tokens. Note the two
baselines are different protocols on purpose: the SERVED census (146 cbs, 2447
dispatches) is a 16-token served run, the KERNEL census (2440) is the
decode-step harness at its four fixed positions. The seven-dispatch difference
is data-dependent routing, not noise, and neither gate may be compared to the
other.

This is the instrument the next fusion needs: carrying a BF16 round into an
upstream F32/Q8_0 kernel must show the population move by exactly the expected
count, or `--update` with a reason.

**The fusion is verified on both paths (round 83).** The probe was slow again
(194.6 s), so the round went to the regression the kernel change needed: the
four-slot selftest, which exercises the same Q5_K kernels through the serving
path.

```text
batch 1: 5.025 tok/s, identical across slots True, sha b3d28506 -> ok
batch 2: 5.081 tok/s, identical across slots True, sha b3d28506 -> ok
```

Both match the pinned fixture and each other, so the BF16 epilogue did not move
the four-slot output either. The remaining rounding fusions (an F32 and a Q8_0
upstream kernel, 143 and 80 dispatches) are each worth ~1 ms and need a copied
rounded kernel; they are deferred behind a fast-phase bank of the 242-dispatch
change already in the tree.

**The fast phase banked both KPIs: 7.331 single-slot, 6.621 four-slot (round
86).** The probe finally read fast (170.3 s, then 138-146 s during the round —
the fastest prefill this campaign has seen), and the strict guard accepted:

```text
single-slot   145.96 / 136.18 / 136.41   median 136.41 = 7.331 tok/s
              (was 6.359 at 157.25; +15.3%)
four-slot     per-slot 7.135, aggregate 7.001, serving 6.621 over 77.3 s
              4/4 byte-identical sha b3d28506   (was 6.188)
```

Both ledgers moved: `coder_kpi` to 7.331 / 136.41 ms, `cluster_kpi` to 6.621.
The text is byte-identical to every earlier run, so the gain is not a different
answer — it is the BF16-epilogue fusion (242 fewer dispatches), the 96-slot
protocol, and the machine's best phase, which this campaign had never managed to
measure at the same time.

`v41_slots.py` gained the same no-regression guard as the single-slot reader, so
a slower four-slot batch can no longer replace a better one.

**The 6.621 four-slot figure now has its second repeat (round 87).** The
campaign requires >=2 identical repeats for a serving claim, and the fast phase
allowed them:

```text
batch 1: 6.642 tok/s, 4/4 identical, sha b3d28506 -> ok
batch 2: 6.275 tok/s, 4/4 identical, sha b3d28506 -> ok
```

The banked 6.621 sits between them. The rates differ because the phase moves
between batches; the OUTPUT does not, which is what the rule is for.

**The fast window closed mid-round (round 88).** A second single-slot attempt to
confirm 7.331 was rejected by the strict guard:

```text
steps 171.96 / 170.94 / 145.32   median 170.94 = 5.850 tok/s
prefill 195.0 -> 162.8 -> 139.9 s within the same round
```

Prefill fell to 140 s by the third run, but the median was already decided by the
first two. The ledger keeps 136.41 / 7.331.

The honest reading: **7.331 is a single fast-phase round, not yet reproduced.**
Its three internal runs were byte-identical and tightly clustered, so the sample
is internally clean, but the phase moved by 55 s of prefill inside one round and
the outer repeat failed. A second fast-phase round should confirm it before the
number is quoted as stable; the same is true of 6.621, whose two repeats
(6.642, 6.275) bracket it but were taken minutes apart in a settling phase.

**The confirmation failed again, and the policy has to change (round 89).** The
probe read 158.9 s, then the round itself saw prefill 175.7 -> 184.4 -> 190.2 s
and a 190.49 ms median (5.250 tok/s), rejected by the guard:

```text
steps 173.08 / 194.26 / 190.49   median 190.49
prefill 175.7 -> 184.4 -> 190.2 s
```

So the phase moves on the scale of MINUTES, not half-hours: a probe that reads
fast does not mean the next round is fast, and 7.331 cannot be reproduced by
re-sampling. The ledger keeps 136.41 / 7.331 as the best measured; the last
stable figure remains 6.359 (157.25 ms).

Consequence for the loop: **KPI re-sampling is frozen.** Until two consecutive
probes read under 150 s, rounds will not spend 13 minutes chasing a window that
closes during the run. The campaign's remaining work is structural (the
stage-dataflow rewrite), and its gate is byte-identity plus the census, not a
stopwatch.

**The merge works: 146 -> 114 command buffers, drain 43 -> 30 ms (round 91).**
The project now hands its uncommitted command buffer to the attention/output
chain on the 32 non-index layers, so those layers pay ONE submission instead of
two. The checks that do not depend on the machine's phase all pass:

```text
served census   146 -> 114 cbs (-32, exactly the non-index layers)
                dispatches 2447 unchanged, kernels 2440 / 20 unchanged
                drain 43.1 -> 29.9 ms in the sample   (-13.2)
text            3/3 byte-identical to the 7.331 run
```

That is the first evidence that the drain is partly the COMMIT and completion
delivery, not only the wait: the no-wait experiment removed the wait and moved
nothing, and this removes the submission and takes ~0.4 ms per saved buffer off
the drain column. The step median could not be banked -- the round measured
213.82 / 207.87 / 134.22 in a phase that swung 200 ms across three runs -- so
the timing claim waits for two consecutive fast probes.

Both baselines are updated through their gates, so the structural change is
recorded rather than drifting.

**The merge is rejected: 182 ms against 138 with it off (round 92).** The paired
A/B the fast-window rule was waiting for finally ran, both arms in ONE
invocation so the phase drift cancels:

```text
base (merge on)     180.51 / 183.81 ms   median 182.16 = 5.490 tok/s
DS4_V41_MERGE=0     140.79 / 136.11 ms   median 138.45 = 7.223 tok/s
                    override faster by 24.0%
```

So the command-buffer merge is a regression, and the census's drain drop
(43.1 -> 29.9 ms) was real but irrelevant: merging makes the buffer longer, and
the GPU cannot start until the host has committed all of it. The 32 saved
commits cost less than the delayed start. That is the same bubble the no-wait
attempt hit in round 41, now with a controlled measurement and a mechanism.

The merge is reverted (`need_host` is unconditional again), the served census
baseline is back to 146 command buffers, and the engine is byte-identical to the
7.331 tree. `docs/V41_DATAFLOW_PLAN.md` is wrong on its central hypothesis:
fewer submissions is not the drain lever, because each submission's host encode
delays the device. The remaining candidate is the opposite -- give the GPU work
sooner and overlap the host -- which the current dataflow cannot do without the
MoE slot map.

**The MoE slot map is not worth building at 90% hits (round 93).** The served
census now reports the expert counters, and they settle the hybrid plan's
premise:

```text
experts 216 hits / 24 misses (90.0%), slab 0.199 GiB
routed_moe 31.2 ms GPU / 49.1 ms wall
```

Trading a ~10 ms slab copy for ~960M MACs of host matvec (~20 ms at best) is a
loss, and the all-CPU path already measured 0.362 tok/s on this export. The
MoE's real cost is its GPU kernels. The plan stays documented as a fallback for
miss-heavy routing, not as a lever here.

**7.331 is reproduced: 7.234 in a second fast round (round 94).** Two consecutive
probes read under 150 s (142.2, 145.1), so the frozen-sampling rule allowed the
confirmation, and it landed where the first sample said it should:

```text
first  145.96 / 136.18 / 136.41   median 136.41 = 7.331
second 133.32 / 138.23 / 142.73   median 138.23 = 7.234   (-1.3%)
```

The strict guard keeps the better number (138.23 > 136.41), but the
reproducibility question is answered: two independent fast-phase rounds, one
week apart in phase terms, both byte-identical, within 1.3%. The earlier "single
round, not yet reproduced" caveat is retired.

That also means the merge revert is fine: the tree as it stands reproduces the
pre-merge level, and the 7.331 does not owe anything to the merged buffer it
briefly had.

**Green state after the revert (round 96).** The whole tree, checked end to end
with no phase dependence:

```text
cargo build --release -p ds4_server --features metal   ok
v41_prefix_rings        1 passed                       (ring snapshot/restore)
v41_q5k_microbench      6 passed                       (kernel prices, NSG/NR0, grouped)
v41_kernel_census       2440 dispatches over 20 kernels   matches
v41_census_check        146 cbs, 2447 dispatches, top sites match
```

Nothing in the campaign is left unverified: the two KPIs are banked and
reproduced, the four structural levers have measured verdicts, and the tree that
produced 7.331 is the tree in the repository. The only open work is the kernel
rewrite on `routed_moe` and `attn_out_chain`, which is a new project.

**The kernel gate was blind to the expert kernels (round 97).** The decode-step
harness printed only the first 20 kernels, and the kernel-census baseline was
recorded from that print -- so every MoE kernel was outside the gate that was
supposed to cover the whole token, on the campaign's top site. Raising the print
to 64 rows and re-recording gives **36 kernels**, and the expert population is
now visible and matches the step: 40 layers x (one pair + one sum6) = 80
dispatches a token, split across three quant paths:

```text
ours:ds4_kernel_mul_mv_id_iq1_m_sum6_f32        28
kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32        17
ours:ds4_kernel_mul_mv_id_iq1_m_pair_swiglu_f32 16
kernel_mul_mv_id_iq2_xxs_sum6_f32                8
ours:ds4_kernel_mul_mv_id_iq2_xs_pair_swiglu_f32  7
ours:ds4_kernel_mul_mv_id_iq2_xs_sum6_f32         4
```

The total dispatch count is unchanged at 2440 -- the cap hid rows, it did not
change the work -- and the gate now fails if any of the expert kernels moves.
That matters for the kernel-parity project, which is exactly a change to those
six kernels and could previously have moved them without the structural gate
noticing.

**The expert kernels' provenance is mixed, and the source switch cannot A/B them
(round 98).** Trying to compare our library with antirez's on the MoE failed in a
way that is itself the finding:

```text
DS4_V41_KERNELS=ours
  ds4_kernel_mul_mv_id_iq2_xxs_sum6_f32 is not in our emitted library
DS4_V41_KERNEL_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32=ours
  ds4_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32 is not in our emitted library
```

`ours_pipeline` searches the EMITTED library; the IQ2_XXS pair shim lives in the
BRIDGE library, where `build.rs` rewrites the antirez kernel to
`ds4_kernel_mul_mv_id_iq2_xxs_pair_swiglu_f32` (the build warning says so). So:

- IQ2_XXS **pair** (gate/up): the shim is already active in the bridge; there is
  nothing to switch to.
- IQ2_XXS **sum6** (down): there is no shim and no emitted kernel. **The down
  projection on those layers is antirez's original kernel.**
- The row-level `DS4_V41_KERNEL_<host>` switch works for emitted kernels and for
  the bridge's raw ones, but not as an A/B between the two libraries for these.

For the kernel-parity project this narrows the first task: the IQ2_XXS down
kernel has no implementation of ours at all, so there is no parity question there
until one exists. The pair kernel's shim, by contrast, is ours and has never been
A/B'd against antirez's original on this workload.

**Four-slot re-verified on the final tree: 6.946 tok/s (round 99).** The C4
figure was banked before the merge experiment and never re-measured on the
reverted tree. Two selftest batches and a reading pass, all byte-identical:

```text
batch 1  6.731 tok/s   4/4 identical, sha b3d28506
batch 2  7.068 tok/s   4/4 identical, sha b3d28506
reading  6.946 tok/s   per-slot 7.450, aggregate 7.295, wall 73.7 s
```

`cluster_kpi` moves 6.621 -> **6.946**. The engine did not change in this
round -- the merge was already reverted, and the tree is the one that produced
7.331 -- so the gain is the machine's phase plus the better sample, not a code
change. The four-slot figure now has three identical-output batches behind it.

**A third fast sample: 7.306 (round 100).** The current fast phase allowed one
more pinned round, rejected only by the guard's 0.3%:

```text
steps 136.04 / 143.57 / 136.87   median 136.87 = 7.306 tok/s
```

That is three independent fast-phase rounds at the same level -- 7.331, 7.234,
7.306 -- all byte-identical, spread 1.3%. The single-slot KPI is not a lucky
window; it is what the tree does when the machine is not in a slow phase. The
ledger keeps 136.41 as the best measured.

**The missing IQ2_XXS sum6 now exists in our library (round 101).** Written as
`ds4_kernel_mul_mv_id_iq2_xxs_sum6_f32` in `handwritten_v41/v41_ext.metal`, in
the same tile-rs ABI as its IQ2_XS twin (`p0` weights, `p1` activations, `p2`
dst, `p3` ids, eight scalars) and looping the six slots itself, because the
"ours" binding passes no `nei0`.

It uses the emitted library's own `ds4_metal_iq2xxs_grid[256]` and
`ds4_metal_ksigns_iq2xs[128]` tables, and the dequant is antirez's layout: 66
bytes a block, `aux32 = q2[2] | q2[3] << 16`, scale `d * (0.5 + aux32 >> 28)`,
grid index `aux8[l]`, sign index `(aux32 >> 7l) & 127`, one `* 0.25` at the end.

The shader compiles (build.rs registers the ext file as a rerun input, so the
metallib was rebuilt), and it is deliberately **not wired**: no source selection
change, no binding change, so the served path is byte-for-byte what it was. The
next step is `sum6_kernel` returning this name for `MoeExpertQuant::Iq2Xxs` plus
a check that the host's `down_groups` matches this kernel's NR0=4 x NSG=2
geometry -- the one place a wrong assumption would show up as a wrong answer
rather than a build error.

**The IQ2_XXS sum6 port broke the bridge and was reverted (round 102).** The
kernel compiled at build time, but the server could not open the Metal bridge:

```text
ds4-server: loading /Volumes/Data/coder/IQ2_XXS …
ds4-server: model load failed: opening the Metal bridge
```

The cause is not visible: the server prints only the `opening the Metal bridge`
context, not the `the V4.1 bridge does not compile: <metal log>` error that
`V41Bridge::open` builds. Worse, the decode-step test opens the bridge and
passes, so the failure is specific to the server's path and nothing in the
diagnostics says why. Two MSL casts were corrected
(`(const device uchar *)` -> `(device const uchar *)`) with no effect.

Reverted to the pre-port `v41_ext.metal`; the server loads again (`model
ready`). The lesson is the diagnostic one: the bridge's compile error is
already constructed and then dropped at the server boundary, so a kernel that
fails to compile is indistinguishable from a model or device failure. Fixing
that comes before retrying the port.

**The compile error is now visible, and it was an address-space cast (round
103).** Printing the anyhow chain (`{e:#}`) at the server's model-load boundary
turned the useless "opening the Metal bridge" into the compiler's own message:

```text
our emitted V4.1 library does not compile:
  program_source:2262:53: error: C-style cast from 'threadgroup ulong *' to
  'const device uchar *' converts between mismatching address spaces
```

`(device const uchar *)(svalues + i)` was casting a THREADGROUP table pointer to
a device pointer; the grid lookup needs `threadgroup const uchar *`. With that
fixed the server reaches `model ready` with the IQ2_XXS sum6 kernel in the
library.

The A/B against antirez's kernel then ran (both arms byte-identical text, so the
dequant and the NR0=4 x NSG=2 geometry are right):

```text
base (antirez sum6)  159.12 / 138.99   median 149.06 ms
ours  (iq2_xxs sum6) 141.42 / 191.52   median 166.47 ms   +11.7% slower
```

A second, order-reversed A/B did not finish: prefill went past 15 minutes with
the machine's page cache cold again. The first comparison is enough to keep the
kernel UNWIRED -- it is correct, it is priced at not-faster, and the honest
conclusion is that a straight port of the reference's own arithmetic does not
beat it. Any gain has to come from changing the arithmetic or the tiling, which
is the actual research.

## Round 66.5 -- the largest named matvec prices as null

First legitimate interleaved arm. The round-66.4 census named
`laguna_q5_K_matvec_fast_r_f32` as the largest dispatchable matvec in the served
V4.1 path (242 dispatches, 9.7% of all dispatches, 2359 tg/disp, 64 thr/tg), so
it was the obvious first lever to price.

**Binding was proven by registered-key name, not inferred from a nonzero count.**
The GEOM dump prints the key the arm must match:

```text
ours:ds4_laguna_q5_K_matvec_fast_r_f32    242 disp ( 9.7%)   2359.0 tg/disp   64 thr/tg
```

`DS4_V41_INTERLEAVE_AB` matches against exactly that string, and the run shows
what success looks like: the warm-up profiles as `control n=0 median NaN` (an arm
that has not yet dispatched), then all three measurement runs alternate
`n=64 control / n=64 doubled`. An unbound arm can never produce n=64 control,
because it takes the control path on every step.

**Result -- null.** Paired deltas within the single process lifetime:

```text
run 1: control n=64 median 156.17 ms | doubled n=64 median 155.36 ms | -0.81 ms
run 2: control n=64 median 157.20 ms | doubled n=64 median 157.10 ms | -0.10 ms
run 3: control n=64 median 194.96 ms | doubled n=64 median 200.46 ms | +5.50 ms
median -0.10 ms   mean +1.53 ms   signs disagree   every effect < 3.6% of a 156 ms step
```

The per-step spread (control 123-235 ms) dwarfs every delta, which is why the
paired in-process design is the only admissible read here and why no wall-clock
number appears above. Conclusion: doubling this kernel moves nothing measurable.
The lever is retired **on evidence**, not on a phantom zero -- worth stating
plainly, because an unbound arm also reports ~0.00 ms and the two are otherwise
indistinguishable.

## Two instrumentation defects found by this round

1. **A treated run was promoted as the KPI.** The run above measured 5.928 tok/s
   against the stored 5.228 and the producer banked it. It should not have: with
   `DS4_V41_INTERLEAVE_AB` set, half the decode steps carried a doubled kernel,
   so the median is a treated number. The overwrite guard compares only speed
   (`median > stored`) and therefore *cannot* catch this -- no speed comparison
   distinguishes "the machine was quick" from "we changed the computation". The
   producer now refuses to promote any run with the arm set (exit 2) before
   spending ~25 minutes on it, and `coder_kpi` was restored to the treatment-free
   5.228 / 191.27 with the treated run parked under
   `coder_kpi.trials.interleave_laguna_q5_K`.

2. **`DS4_V41_LOG` was silently ignored.** `v41_coder_round.py` hardcoded its log
   path and overwrote the caller's export, so the documented knob did nothing and
   the promised log file was never created. This is how the round first appeared
   to produce no interleave output at all -- the data was in
   `/tmp/ds4-coder-round.log` the whole time. It now honours the environment.

### Sizing the next arm, and a misparse worth recording

Correcting an arithmetic slip made while choosing the next arm, because the
corrected numbers change the bet. The GEOM columns are `disp`, `tg/disp`,
`thr/tg`, and a **total** thread count -- not a per-dispatch one:

```text
kernel_dsv41_bf16_linear   551 disp (22.1%)    7.8 tg/disp   256 thr/tg    1101568 threads
kernel_dsv41_quantize       56 disp ( 2.2%)   32.3 tg/disp    32 thr/tg      57856 threads
ours:ds4_laguna_q5_K_matvec_fast_r_f32  242 disp (9.7%)  2359.0 tg/disp  64 thr/tg  36536320 threads
```

Read the total as per-dispatch and the two kernels invert. Correctly:

| kernel | dispatches | threads per dispatch | total threads |
|---|---|---|---|
| `kernel_dsv41_bf16_linear` | 551 | **1,999** (7.8 tg x 256) | 1.1M |
| `laguna_q5_K_matvec_fast_r_f32` | 242 | **150,976** (2359 tg x 64) | 36.5M |

So `bf16_linear` has 2.3x the *dispatches* but only 1.3% of the *threads per
dispatch*: it is hundreds of very small dispatches (7.8 threadgroups each), which
is a latency/launch shape rather than a throughput one. Laguna was the opposite
-- fewer, far fatter dispatches -- and laguna priced **null**.

Two consequences for the next arm, stated before the measurement rather than
after it:

1. `kernel_dsv41_bf16_linear` is 551 dispatches of ~2,000 threads. If a step's
   cost were dominated by per-dispatch overhead rather than thread work, this is
   exactly where it would hide, and doubling it should show up clearly. That
   makes it a *good* test of the overhead hypothesis and a poor test of the
   throughput hypothesis.
2. Its own source comment calls it "the ceiling arm. Wrong bits by construction."
   Doubling a wrong-bits rounding kernel can change the output bits, so the
   byte-identical gate must be checked on this arm specifically -- a delta here
   is only readable if the gate still holds.

Neither number is a cost. Dispatch count and thread count are **work**, not
wall time, and the only admissible pricing remains the in-process paired delta.

## Round 66.7 -- the largest named kernel prices null, and so did the one before it

The pre-registered arm ran. `DS4_V41_INTERLEAVE_AB=kernel_dsv41_bf16_linear`,
three runs, expert cache 72, unset afterwards. Exit 0, three generations all
byte-identical, and the producer printed `NOT PROMOTED:` -- the treatment gate
added in round 66.6 worked in production for the first time: it measured the
arm and then refused to promote it, so the pricing evidence survived while
`coder_kpi` stayed at 5.228.

The eight `ds4-interleave` lines, verbatim:

```text
[kernel_dsv41_bf16_linear]: control n=0 median NaN ms | doubled n=1 median 214.00 ms | paired delta NaN ms
[kernel_dsv41_bf16_linear]: ctrl min inf max -inf | treat min 214.00 max 214.00 (spread is the drift this cancels)
[kernel_dsv41_bf16_linear]: control n=64 median 227.79 ms | doubled n=64 median 226.35 ms | paired delta -1.44 ms
[kernel_dsv41_bf16_linear]: ctrl min 147.77 max 267.32 | treat min 148.84 max 278.85 (spread is the drift this cancels)
[kernel_dsv41_bf16_linear]: control n=64 median 205.23 ms | doubled n=64 median 210.24 ms | paired delta +5.02 ms
[kernel_dsv41_bf16_linear]: ctrl min 147.39 max 238.73 | treat min 153.14 max 242.11 (spread is the drift this cancels)
[kernel_dsv41_bf16_linear]: control n=64 median 220.85 ms | doubled n=64 median 227.06 ms | paired delta +6.21 ms
[kernel_dsv41_bf16_linear]: ctrl min 154.44 max 256.38 | treat min 154.13 max 261.69 (spread is the drift this cancels)
```

The warm-up line is `control n=0 -> doubled n=1`, which is the binding shape:
the first step binds the arm, so only the odd tokens after it are doubled. All
three real runs then report `control n=64 / doubled n=64`, so the arm bound and
the deltas are real. Per-run deltas are **-1.44, +5.02, +6.21 ms**, median
**+5.02 ms**, against a ~210 ms step. One run of three has the opposite sign,
and the within-run spread is 120-130 ms -- 20x the effect being priced.

So the pre-registered consequence 1 came back negative. The family with the
most dispatches in the whole step, the one shaped most like launch overhead,
did not price as launch overhead. The byte-identical gate held, which settles
consequence 2 in the arm's favour: doubling `bf16_linear` is idempotent
(`bf16(bf16(x)) == bf16(x)`), so the duplicate launch is a pure cost probe and
changes no bits. That is why the run is a valid null rather than a broken one.

### The finding is the instrument, not the kernel

Round 66.5 doubled the largest matvec by thread count and got median -0.10 ms.
Round 66.7 doubled the largest family by dispatch count and got median +5.02 ms.
The two arms are opposite in shape -- 242 dispatches of ~151k threads versus 551
dispatches of ~2k threads -- and both bound, and both came back null. If either
family dominated a ~210 ms step, one of these doublings would have moved the
median well past its own spread. Neither did.

That does not prove no single family dominates. It shows that **doubling one
named family cannot resolve a cost that is a few percent of a step**, because
the host drifts ~40% within a single 3-run protocol while the effect being
measured is ~2-3%. The instrument's noise floor is above the effect size it is
being asked to resolve. Further single-family doublings at this protocol cost
75-90 minutes each and cannot repay it.

This is the same conclusion round 59 reached from the other direction: the
time-priced sites (round 59 quoted `attn_out_chain` 73.1 ms, `routed_moe` 66.6
ms warm -- **test-path** readings, roughly 2.2x the served cost) are host-side
span labels, not dispatchable pipelines, and they were never the dispatch-count
leaders. Round 66.7 independently confirms that ranking by dispatch count does
not rank by cost.

The served figures quoted in this paragraph were themselves superseded. It said
31.4 ms and 32.2 ms; round 66.9 re-read them off the served path as a 385-row
steady-state aggregate and measured **`routed_moe` 31.7 / `attn_out_chain` 29.2 /
`attn_project` 16.9 ms** (440 / 1156 / 760 dispatches). The 16.1 ms quoted here
earlier is superseded by the same reading. Neither pair was rewritten in place,
because the disagreement between a hand-picked window and a full aggregate is
itself the evidence that the aggregate is the one to quote -- see round 66.9.

### What the next arm should be instead

Not another single-family doubling. Either:

- an instrument that measures cost directly -- the census's `by_site_gpu_ns`
  gives GPU ms per site, which is a price ranking rather than a work ranking;
  or
- a lever that changes total work across many dispatches at once, so the effect
  is large enough to clear the host's drift.

Either way the evidence must be a count or byte argument, not a wall-clock
delta on a single family. `fused_bf16_round` was already rejected on these
grounds (178.74 ms against 165.81 ms), and it is worth noting it and this arm
are two independent probes of the same subsystem, both negative.

## Round 66.8 -- the step is ~30% GPU, and the top three sites hold 94.8% of it

Round 66.7 asked for an instrument that measures cost directly instead of
another single-family doubling. That instrument already existed: the census
added in round 66.4, gated at `gen.rs:880` by `DS4_V41_CB_CENSUS=1`, which
prints `by_site_gpu_ns` for the top six sites. It had never produced a row,
because the served path could not finish a prefill at all.

### First, the blocker

F16 is cleared. `v41_bridge.rs:10101` (`pair_kernel`) and `:10116`
(`sum6_kernel`) named `ds4_kernel_mul_mv_id_iq1_s_pair_swiglu_f32` and
`..._sum6_f32` for `GgmlType::IQ1_S`, but neither symbol existed in the
concatenated emitted library, so the warmup prefill returned HTTP 500:
`Function '..._pair_swiglu_f32' does not exist`. Both kernels were appended to
`benchmarks/ds4_msl/handwritten_v41/v41_ext.metal` (`pair_swiglu` at 761,
`sum6` at 877), matching the 22-buffer and 12-buffer signatures of the IQ1_M
pair/sum6 kernels, and `v41_bridge.rs` gained `require_defined()` so a named
arm is refused at admission rather than at prefill.

The guard test `v41_moe_quant_table` went from `3 passed; 1 failed` to
`4 passed; 0 failed`. The negative path was proven too: truncating
`v41_ext.metal` before the IQ1_S block restored the red panic, and restoring
the file returned it to green -- so the check is not vacuous. `mtlcheck`
compiled the concatenated source (152715 bytes, `LIBRARY COMPILED OK`), and the
`iq1s_check` oracle put sum6 at worst absolute error `1.574e-5`
(relative `1.545e-6`), `VERDICT: MATCH`, over four seeded patterns.

Two earlier served attempts had failed with the same 500 -- and a third failed
the same way *after* the source fix, because `bench/v41_served_bench.py` never
builds and the binary predated the `.metal` edit. Rebuilding once made the
third run exit 0. When a served run 500s on a symbol that is plainly in the
source, compare the binary's mtime to the `.metal` file's mtime first.

### Then, nine census rows

With cache 72, `DS4_V41_CB_CENSUS=1`, one warm run and one warmup pass, the
census printed rows on all four tokens of both passes. Per-site medians over
all nine tokens, `{gpu ms} / {wall ms} / {dispatches}`:

```text
routed_moe      32.20 / 51.20 /  560
attn_out_chain  31.40 / 49.40 / 1399
attn_project    16.10 / 30.40 /  761
matvec_q6_K      2.40 /  1.50 /    5
indexer_score    1.10 /  7.80 /   56
```

The top three sites are **79.70 ms of a median 84.2 ms GPU busy: 94.8% of GPU
time across 2720 of 2846 dispatches**. The printed six account for essentially
all head GPU, so the GPU accounting is complete -- there is no fourth site to
find, and `matvec_q6_K` (2.40 ms GPU against 1.50 ms wall) is the only site
where wall is below GPU.

### The finding is the flat GPU

GPU busy is **84.2-85.4 ms on every one of the nine tokens** while the measured
step swings from 251.4 ms to 7242.1 ms -- a range of ~20x. The swing is
entirely host-side and it tracks the expert-cache hit rate exactly:

- 100.0% hit -> step 251.4 / 278.1 / 287.4 / 292.5 ms, encode 14.0-14.5 ms
- 45.0-60.4% hit -> step 5505.3 / 5663.2 / 6701.0 / 7242.1 ms, encode
  3772-6563 ms

`routed_moe`'s wall/GPU ratio moves from 1.5x (hot) to 24x (cold `tok3`) at a
**constant 560 dispatches**. That is the signature of host stalling, not of
kernel cost. A hot step is roughly 84 ms GPU + 14 ms encode + 44 ms drain +
~135 ms other host, i.e. **~30% GPU and ~70% host**.

Two consequences follow, and they are the ones that matter for the target:

- The earlier reading that encode was the long pole came from the cold path.
  Encode is 14 ms hot; the census shows the ~20x swing is cache misses.
- Even deleting *all* host time caps the Coder at ~84 ms/step, or **~11.9
  tok/s** -- not 24.8. The target needs a real ~3x cut in GPU kernel work at
  those three sites on top of any host work.

### What this does not license

The census prints its six sites **sorted by GPU time**, so a wall-heavy but
GPU-small site is invisible. GPU accounting is complete (~95% of head GPU);
wall accounting is not. And `attn_out_chain` / `routed_moe` / `attn_project`
are host-side span labels that match **zero** dispatchable pipelines, so they
can be priced as spans but can never be interleave arms. That is settled and is
not reopened here.

Nothing in this round is a wall-clock claim. The census run used
`prompt=5tok`, `gen=4tok`, `--runs 1` -- not the frozen protocol -- so its
`step(engine)` values (cold 4758.45 ms, warm 277.33 ms) must never be compared
against the 191.27 ms KPI. Only `by_site_gpu_ns` is admissible, and only as a
site ranking. Dispatch counts remain work, never cost.

### Correcting a repeated figure

Round 66.7's section above quoted `attn_out_chain` 73.1 ms and `routed_moe`
66.6 ms as "warm". Those are **test-path** readings. On the served path the
same sites measure 31.40 ms and 32.20 ms, about 2.2x lower, and `attn_project`
is 16.10 ms rather than 36.67 ms. The same test-path numbers are banked in
`coder_kpi.gpu_floor` (102.0 ms busy, ceiling 9.8 tok/s), in
`coder_kpi.census_after_mirrors` (106.5 ms busy, 68.2 ms host, sites 73.11 /
66.57 / 55.06 / 36.67 / 9.32), and in the GEOM comment in `gen.rs`. The served
equivalents are ~84 ms busy with sites 32.20 / 31.40 / 16.10. Until those are
rewritten, any site-level ms quoted from them is inflated by roughly 2x.

### What the next arm should be

Cut GPU work at `routed_moe` and `attn_out_chain` together -- 63.6 ms of the
84 ms -- with the expert cache pinned at 100% hit, because the 45-60% cold
state inflates wall time ~20x and would swamp any kernel delta. Do **not** price
another single family by doubling: `laguna_q5_K` (242 dispatches) priced -0.10
ms and `bf16_linear` (551 dispatches, the largest family at 22.1%) priced +5.02
ms. Those two bracket the dispatch ranking and both are null.

## Round 66.9 -- the census was hiding the host, and the host was hiding nothing

Two instrument defects, one dead end, and a corrected budget. The measured
number has not moved: **5.228 tok/s / 191.27 ms**, 3/3 byte-identical runs.

### The census reported a step it could not explain

`census_summary` sorted every site by GPU time and printed the top six. A host
charge has no GPU time by construction, so `moe_slab` and `bf16_widen` could
never reach those rows however large they grew. The printer would happily emit
"GPU 82.9 ms" beside a 196 ms step and leave 113 ms unaccounted for, which
reads as if the step were mostly GPU. It is not.

The fix splits host sites out with the `BridgeCost::is_host_site` predicate that
already existed, ranks them in their own block, and prints them as HOST rather
than as command buffers. This is the third time this campaign has been bitten by
the same shape -- **a tool that truncates its own output gets read as a property
of the system it measures** -- so the general form is worth stating: when a
printer shows a subset, it must show the total it is a subset of.

### What the host block says, and what it does not

129 warm census rows at the frozen protocol, expert cache 72. Only `moe_slab`
appears; `bf16_widen` never does:

    host total 17.9 ms of the 216.5 ms step (8%)
    moe_slab           17.9 ms HOST

Every host-block total in the run is 9.5-17.9 ms, all of it `moe_slab`. **The
host sites are 4-8% of the step.** The 109.2 ms "host half" that an earlier
round derived as `step - GPU` was never host work; it was `encode` and `drain`
misread as one lump.

### `bf16_widen` was a cold-log artifact, and is retracted

An earlier reading took 1.85 ms/call x 58 calls ~ 107 ms from
`/tmp/ds4-coder-cost.log`. That log has `expert_hits=0 misses=240` -- it is a
cold run measuring cache fill. `bf16_widened` returns early on a hit and charges
nothing. In the warm census it is absent from every host block. It is not a
steady-state cost and must not be quoted as one. The general form: **a memoized
code path charges nothing on a hit, so a cold log overstates every charge site
that memoizes.**

### The split that actually closes

    GPU busy (kernel throughput)    82.5 ms   42%
    host data movement (slab)        8.3 ms    4%
    encode (build cmd buffers)      34.7 ms   18%
    drain (submit + completion)     61.0 ms   31%
    --------------------------------------------
    sum                            186.5 ms of 195.0 ms (96%)

`encode` is 34.7 and not 43.0 because `encode_ns` is measured from command-buffer
open to `wait_and_charge_gpu`, so it **already contains** every
`charge_host_site` interval: `open_host_ns` is subtracted from `by_site_ns`
(v41_bridge.rs:2107 and :1348) but never from `encode_ns`. Subtracting the host
charges once avoids counting them twice. An interval is not a pure-CPU measure.

`drain` is not host compute either. It is `blocked.saturating_sub(gpu)`
(v41_bridge.rs:2173): the host blocked in `wait_until_completed()`, i.e. submit
latency plus completion delivery.

### The step is serialized, and that is the actual finding

Every command buffer is built, committed and then hard-waited before the next is
opened. The GPU is therefore busy **42%** of the step. 151 command buffers and
2465 dispatches per token, and the GPU idle for 58% of the wall time.

Two ceilings follow, and they are the shape of the problem:

- kernels free  -> 104.0 ms -> **9.62 tok/s**
- host+sync free -> 82.5 ms -> **12.12 tok/s**
- target         -> 40.32 ms -> **24.8 tok/s**

The target is **below both ceilings**. A kernel cut alone cannot reach it and a
serialization cut alone cannot reach it. This is a 2x-on-two-axes problem, not
the 3x-on-one that an earlier note claimed -- and that note was wrong in the
discouraging direction.

### A dead end, recorded rather than deleted

`DS4_V41_NO_WAIT=1` was run as an A/B arm to price the serialize cost, on the
theory that deferring every wait should collapse `drain`. It is not a lever.
`v41_decode_step_runs.rs:152` documents why: the logits guard is deliberately
NOT bypassed for this flag, because a guard firing at position 0 is what makes
it a READBACK DETECTOR rather than a broken arm. Deferring the wait is unsafe,
and the arm exists to catch readbacks. Its wall time is not a ceiling. Pricing
serialization needs a real change -- batching submits at a coarser boundary with
the pool cursors made safe -- not a flag.

### Encode tracks neither count

Across the warm rows, `encode` runs 24.2-62.6 ms:

    corr(encode, dispatches) =  0.047
    corr(encode, cbs)        = -0.335
    dispatches are near-constant: 2440-2498

So `encode` is not per-command-buffer (negative correlation) and not
per-dispatch (none). "285 us/cb" and "17.4 us/dispatch" are both misleading
statistics. The remaining consistent explanation is host blocked on driver-side
submission backpressure, which varies with queue depth rather than with command
count -- the same serialization signature.

### A boundary worth knowing

The served model at `/Volumes/Data/coder/IQ2_XXS` contains **no IQ1_S tensors**.
Its routed-expert kernels are IQ1_M / IQ2_XXS / IQ2_XS. The hand-written IQ1_S
`pair_swiglu` and `sum6` kernels added this campaign are correct and verified and
they unblock the prefill 500 on an IQ1_S export, but **the served benchmark never
dispatches them**. No arm should be sized around them.

## Round 69 -- the drain split, and the half that does not move

`drain = blocked - gpu` lumped two quantities whose fixes point in opposite
directions, and the reasoning was already written down one module away
(`macos.rs:5078`): `pre` = commit -> `GPUStartTime` is submit latency, queue wait
and residency, while `post` = `GPUEndTime` -> host wake is completion delivery.
Batching attacks `pre`; a shared event attacks `post`. Round 66-68 could not tell
which one the 61 ms was, so the arm was being designed on an assumption.

The served path could never see the split: `commit_wait_traced` is a
`MetalDispatcher` method and every call site is one of its own `*_impl`
methods. So the split is now wired into `v41_bridge::wait_and_charge_gpu` behind
`DS4_V41_DRAIN_SPLIT=1` (off by default, no cost when off), reusing the existing
`mach_now_secs` / `cb_gpu_start_end_secs` helpers, and printed from
`census_summary` only when nonzero.

The split is only meaningful if `mach_now_secs()` shares `GPUStartTime`'s
timebase. If it did not, `pre` and `post` would be an epoch-sized constant that
still summed to the right total -- wrong while looking right. `timebase_check.rs`
settles it directly: 25/25 samples put the GPU window inside the bracket, with
`pre` +0.08..+1.79 ms and `post` +0.08..+0.24 ms. A wrong timebase gives ~1e9 s
offsets and cannot pass by accident.

### The instrument reconciles

129 tokens, cache 72, one run:

```
drain split: pre 57.5 ms (submit/queue) + post 22.9 ms (delivery) = 79.6 ms of the 79.6 ms drain; post is 28.8%
```

`pre + post = drain` to within **0.100 ms on every one of 129 tokens**, and to
0.05 ms on 123/129. Two independent clock sources -- an `Instant` bracket and the
GPU's own mach timestamps -- agreeing that tightly is the evidence that the split
is real rather than an artifact of when the brackets were sampled.

### Pre dominates, and the control shows why that matters

**`pre` is 72.2% of drain; `post` is 28.8%.** `pre > post` in 128/129 tokens, so
the aggregate is not carried by a tail.

The run happened to span a healthy period and a 13x degradation, which turns it
into a controlled comparison rather than one average:

| segment | step | GPU | encode | drain | pre | post | pre % of drain |
|---|---|---|---|---|---|---|---|
| first third | 168.1 | 78.4 | 35.8 | 47.5 | 25.3 | 22.3 | 53.2% |
| middle third | 730.6 | 85.0 | 34.9 | 605.7 | 582.7 | 23.8 | 96.1% |
| last third | 175.0 | 78.7 | 35.6 | 48.5 | 25.7 | 22.7 | 53.1% |

`post` is 22.3 / 23.8 / 22.7 ms -- a 1.5 ms spread while `pre` swings **23x**.
GPU (78.4 / 85.0 / 78.7) and encode (35.8 / 34.9 / 35.6) are flat too. So the
completion-delivery path is insensitive to the contention that has cost this
campaign two rounds, and the entire stall lives in submit/queue wait.

This is the decision the instrument existed to make. The dichotomy at
`macos.rs:5078` was framed as "one or the other"; on the served path it is
overwhelmingly `pre`. A `MTLSharedEvent` would optimise the half that does not
move. **The batching arm attacks the axis that actually moves.**

What this does *not* do is price batching. The healthy-regime `pre` is 25.3 ms of
submit + queue + residency, and the submit-overhead projection was measured
through this axis but on noop kernels. The arm still has to be run interleaved
and counted, per the standing rule. This run's wall clock is unusable, and the
gate said so: 452.59 ms against the stored 191.27 ms, ledger not overwritten.

### Two defects found by reading, one of them real

- **A stale binary almost read as a broken instrument.** The first attempt
  printed no split line. `target/release/ds4-server` predated the change --
  building `-p ds4_metal` refreshes the rlib but never relinks the executable the
  round actually runs. Caught by comparing mtimes and confirmed by
  `strings target/release/ds4-server | grep DS4_V41_DRAIN_SPLIT`. Rule: a missing
  census line is evidence about the binary first and the code second.
- **`bench/v41_coder_round.py` pins `DS4_V41_SLAB_PREAD=0`** unconditionally at
  `:53` and `:112`, inside a literal `env.update({...})`, so it overrides the
  caller. The bridge's semantics are `!= "0"`, i.e. pread is **on** by default,
  and the decode-step test path inherits that. So the served KPI has always
  measured the `copy_nonoverlapping` slab path while the test census measured the
  `pread_span` path. `moe_slab` is 14.1-17.9 ms HOST per token, among the largest
  host costs, so this is not cosmetic. It is **not** patched: every stored KPI was
  taken with pread off, and flipping it would silently restate the baseline. It
  needs an interleaved A/B, and `pread_stats()` already reports `PREAD_TAKEN` /
  `PREAD_DECLINED` so the arm can be shown to have taken effect without wall
  clock.
- A third suspected defect was **not** one: `out_pool_footprint()` never used
  8/512. There is exactly one default pair in the file (128/1536 at `:1186`/`:1190`)
  and the doc comment already agreed. Acting on the stale note would have
  introduced the inconsistency it claimed to fix.

## Round 68 -- batching is the lever, the served path already batch-16, and drain is the axis the host owns

Round 67 ended with one arm left standing: open fewer command buffers, at a
coarser boundary. This round measured that idea model-free before touching the
bridge, and the answer came back with a shape nobody had priced.

### The probe, interleaved in one process

`crates/ds4_metal/examples/submit_overhead.rs` encodes a no-op kernel over
`set_buffer`/`set_bytes`/`dispatch_threads` in three patterns, and the harness
runs all three inside **one process lifetime** -- which is the only reason the
comparison is admissible under the round-66 drift constraint. Three repetitions:

| pattern | ops/s |
|---|---|
| `per_op_submit_wait` (today's shape) | 3906.8 / 4588.9 / 4010.5 |
| `batched_in_cmdbuf`, N=16 | 45379.1 / 51645.3 / 48405.1 |
| `batched_in_cmdbuf`, N=64 | 112574.7 / 156193.0 / 119997.0 |
| `batched_in_cmdbuf`, N=256 | 214738.8 / 277285.1 / 217853.0 |
| `commit_no_wait_until_last` | 3884.2 / 16996.4 / 34453.0 / 37912.0 |

Two findings, and the second one is the useful one.

**The win is batching, not waiting.** `commit_no_wait_until_last` -- one command
buffer per op, every one committed, only the last awaited -- is the *weaker*
pattern at every batch size at or above 16, and the gap **widens** with N: at
N=256 it manages 37912 ops/s against the batched form's 214738, a factor of 5.7.
So the cheap substitute ("just stop waiting") is dead by measurement, arriving
independently at the conclusion round 67 reached by reading the source. The
mechanism is amortization of per-command-buffer processing, not the removal of
CPU submit latency.

**The served path is already at batch 16.** The bridge opens 151 command buffers
per token and issues 2465 dispatches -- 16.2 per buffer. Its implied throughput,
`2465 / 61.0 ms = 40410 ops/s`, lands within 11% of the probe's N=16 point. That
agreement is worth more than either number alone: a served-mode census and a
model-free microbenchmark, measuring different things, converge on the same
operating point -- which is what makes the measured 61.0 ms drain believable.

It also bounds the payoff. The remaining step is 16 -> 64/256, not 16x. The
upper-bound projection is **6.17-6.91 tok/s**, +18% to +32%: at best 28% of the
24.8 target. Batching is necessary progress and is not a solution, exactly as the
two-ceiling finding predicted.

### Why the arm cannot simply drop the wait

The wait is not incidental serialization. In `v41_bridge.rs:2155-2158`, inside
`wait_and_charge_gpu`:

```rust
// Every input buffer this command buffer read is now free, so the
// pool's cursors go back to zero. This is the whole safety argument for
// reusing them, and it lives next to the wait that makes it true.
self.upload_cursor.lock().unwrap().clear();
```

The cursor is consumed at 1735, where it hands out `entry[idx]` and increments.
It is reset at exactly three sites -- 1325, 1342, 2158 -- and every one sits
adjacent to a wait. The output pool is on by default (1249-1250). So there is no
path that returns the cursor to zero except a completed fence, and deferring the
fence means handing the GPU a buffer it may still be reading: silent corruption,
not a slowdown. The arm requires re-keying the pool on a token/epoch and keeping
**one** fence per coarser boundary. That is the real work, and it is why this
round did not attempt it.

### The regression that turned out to be a calibration

The served re-run came back at 631.76 ms -- 3.3x the stored baseline. The gate
rejected it ("slower than the stored 191.27 ms; ledger not overwritten"), which
is correct. Decomposed against the round-67 warm log, though, the shape is
informative rather than alarming:

| axis | warm (67) | now (68) | ratio |
|---|---|---|---|
| command buffers | 151 | 151 | 1.00x |
| dispatches | 2465 | 2465 | 1.00x |
| GPU busy | 82.5 ms | 80.0 ms | 0.97x |
| encode | 43.0 ms | 37.0 ms | 0.86x |
| **drain** | **61.0 ms** | **615.1 ms** | **10.08x** |
| step | 195.0 ms | 747.1 ms | 3.83x |

Identical work. The device is not slower -- GPU busy *fell*. The host is not
slower at building command buffers -- encode also fell. The entire regression
sits in drain, which is submit latency plus completion delivery. The only code
change between the two runs was a documentation comment.

So drain is the axis this host owns, and it moved 10x underneath an unchanged
binary. Two consequences. First, it retroactively justifies round 67's refusal
to price anything on wall-clock A/B: an arm measured in this window would have
appeared 3.8x worse without a single change to its own cost. Second, and more
sharply, the batching arm's payoff **is** a drain reduction, so it cannot be
confirmed by any wall-clock reading taken in a window like this one. It must be
confirmed by counting command buffers actually opened. No cause is claimed here
for the 10x -- no thermal warning was recorded and load was comparable to the
baseline window -- and the entry deliberately does not invent one.

## Upstream V4.1 Metal catch-up (2026-12-19)

The vendored `benchmarks/ds4_msl/upstream_v41` tree was synced from antirez/ds4
`8db1d1d` to `3ac9b79` (2026-12-18): `ds4_metal.m` and all V4.1 `.metal` files
were refreshed, including the new V4.1 kernels and the updated structs for
`dsv41_candidates` (`mask_stride`), `dsv41_rope` (`round_all`), `dsv4_hc_expand`
(`round_bf16`, `round_block_in`), and `dsv4_hc_weighted_sum` (`round_bf16`).
Host-side Rust changes in `v41_bridge.rs`:

- `RopeArgs`, `HcExpandArgs`, and `HcWeightedSumArgs` carry the new fields;
  `hc_expand` and `hc_weighted_sum` now use the kernels' fused BF16 rounding
  instead of a trailing separate BF16 dispatch.
- The reference `slots6` pair kernel receives its new buffer-19 slot map and the
  reference `slots6` Q2_K sum6 receives its carry buffer and `uint2` span
  (`[0, 6)` for the resident path). The Ours arms keep their old bindings.
- `kernel_dsv41_quantize` and `kernel_dsv41_rope` now carry upstream's exact FP4
  divisions and `round_all` flag.

Device-side tile-rs changes: `ds4_kernel_dsv41_candidate_blocks` and
`ds4_kernel_dsv41_candidate_filter` now expose upstream's fifth scalar
`mask_stride` (`filter` uses it for the row mask pitch). The emitter fixture and
gate were updated in the tile-rs `v41-metal-catchup` branch and the generated
`emitted_v41/v41.metal` was regenerated.

Oracle compatibility: `crates/ds4_metal/tests/v41_ref` was recorded against
`8db1d1d`. Upstream's later router softplus fix (`0719a0b`) changes
`moe_route_probs` / `moe_route_weights` and downstream logits, so the
affected router softplus kernels in `unary.metal` and `dsv4_misc.metal` keep the
`8db1d1d` expression until the checked-in oracle is re-dumped against `3ac9b79`; all other synced V4.1
kernels carry the newer bodies. Upstream's SSD progressive-dispatch host
changes (`a804790`, `a6de644`) are not ported: ds4-rs has no asynchronous SSD
expert pread pool to dispatch against.

