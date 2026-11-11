# Handoff: DeepSeek-V4.1-Flash Coder decode campaign

Date: 2026-11-11. Repo: `/Users/yijun/ds4-rs-metal`, branch `v41-flash`.
Goal id: `goal-d56cf824-68b6-4295-a0d9-6e33840d67fa` (blocked, disarmed).

## Objective

Raise served warm decode from the recorded UD-IQ1_S 6.754 tok/s to the
llama.cpp reference of **24.8 tok/s** on the six-shard GSQ-RCO Coder export,
four slots, 256K context, measured by the committed ledger.

**Current accepted state: 6.031 tok/s single-slot, 165.81 ms/step, 256K,
3 x 128 generated, byte-identical output. Gap 4.11x. 24.8 is not reached.**

## Reproduce the KPI

```bash
cd /Users/yijun/ds4-rs-metal
cargo build --release -p ds4_server --features metal
python3 bench/v41_coder_round.py --dry-run
```

- Model: `/Volumes/Data/coder/IQ2_XXS` (the binary resolves the first shard)
- 1019-token prompt, 128 generated, ctx 262144, 1 warm-up + 3 runs
- warm memcpy slab, `DS4_V41_SLAB_PREAD=0`, default 72-slot expert cache,
  18-thread copy
- Ledger: `benchmarks/v41/state.json` (`coder_kpi.current`)
- The generated fixture text is in the harness and is the byte-identity gate.

## What is accepted

Git history (latest first):

- `756363a` reject routed NR0=8 on correctness
- `b03a8bb` tile-rs applicability finding
- `c6a59d9` reject caller-owned down-copy overlap
- `79a5d91` add `docs/MOE_HYBRID_PLAN.md`
- `f916106` reject ported CRF ClassLRU policy
- `9c05d2c` device Q buffer + KV window, **6.031 tok/s**
- `2f72232` device raw-KV ring, 5.726
- `b896ccf` device index-cache mirror, 5.557
- `1bdea5b` committed Coder harness
- `57cd1a2` progress notice

The accepted optimization chain, all at 256K and byte-identical:

| step | median | tok/s |
|---|---:|---:|
| context-matched baseline | 206.79 ms | 4.836 |
| device index cache | 179.96 ms | 5.557 |
| device raw-KV window | 174.65 ms | 5.726 |
| device Q + KV blit | 165.81 ms | 6.031 |

## Where the time goes

Post-mirror census:

```text
GPU busy   ~106.5 ms/token
host       ~68 ms/token
step       165.81 ms
target     40.3 ms/token for 24.8 tok/s
```

Per-site: `attn_out_chain` ~73 ms, `routed_moe` ~67 ms, `moe_slab` ~55 ms,
`attn_project` ~37 ms; ~146 command buffers/token.

Even deleting all host time caps the engine at ~9.8 tok/s. Four concurrent
tokens would need ~426 ms of current GPU work, so the derived four-slot
aggregate ceiling is ~9.4 tok/s. This is a derivation from the single-slot
GPU busy, not a measured four-slot run.

## Blocking conditions

1. **GPU kernels.** `attn_out_chain` and `routed_moe` must be rewritten to
   roughly halve their 73 + 67 ms. The Coder HC tensors are F32, so the fused
   path is already active; the cost is real kernel work, not a fallback.
2. **Four-slot harness.** `ds4-server` has one GPU worker and no parallel-slot
   batching. The objective's four-slot/256K concurrency is not matched. A
   four-slot aggregate has not been measured.
3. **tile-rs is not ingestible.** `tile -i -f msl
   benchmarks/ds4_msl/emitted_v41/v41.metal` reports every kernel `[0 ops]`,
   `tile plan: not computable`, `bounds UNKNOWN`. A tile-DSL port of the
   Q5_K/IQ1_M/IQ2_XS dequant matvec is required before `tile -O4` is useful.
4. **Reference constraints.** The installed llama.cpp 0.4.1 has no
   `deepseek41` architecture; 24.8 cannot be reproduced here. ds4.c rejects
   both available V4.1 exports with `unsupported V4.1 Engram row encoding`.

## Measured negatives — do not repeat

All at 256K unless noted:

- no-wait mix/project: 243.02 ms (GPU bubbles)
- LFU expert cache: wrong output, 285.26 ms
- llama.cpp ClassLRU/CRF: 196.65 ms
- plan-protected LRU: 191.19 ms
- fused BF16-round Q5_K/Q6_K matvec: 178.74 ms
- expert prefetch: 182.13 ms
- caller-owned pair/sum6 split + deferred down copy: 223.11 ms
- routed `ROUTED_NR0` 4->8: wrong output (one-token probe returned `"-"`)
- cache 48/64/72/80/96, pool bucketing, grouped projections, no-copy experts,
  Q5 row/simdgroup changes, pread/memcpy, slab depth: rejected earlier

The single command buffer and the original LRU remain the best measured
configuration.

## Key code

- `crates/ds4_metal/src/v41_bridge.rs`
  - `LayerPool` and `slot_for` (72-slot LRU expert cache)
  - `hc_mix_norm_then_project` (device Q/KV return, window blit)
  - `attention_decode_heads` / `encode_attention_decode_heads`
  - `encode_routed_moe` (borrows its command buffer; do **not** commit inside)
  - `attention_output_then_after_attention`
- `crates/ds4_metal/src/v41_step.rs`
  - `decode_step(..., capture: bool)`; Coder runner passes `false`
  - per-layer KV window and `AttentionDecode`
- `crates/ds4_metal/src/v41_runner.rs` — server decode runner
- `benchmarks/ds4_msl/emitted_v41/v41.metal` — IQ1_M/IQ2_XS pair/sum6,
  Q5_K/Q6_K, attention kernels
- `benchmarks/v41/state.json` — KPI and trial ledger
- `docs/DS4_V41_FLASH.md` — campaign history
- `docs/MOE_HYBRID_PLAN.md` — llama.cpp MoE cache design and integration order

## Next work, in order

1. Hand-written attention-output/routed-MoE kernel rewrite. The row mapping and
   dequant must be designed together; changing `NR0` alone is wrong.
2. Four-slot batching in `ds4-server`, or an explicit engine-relative target.
   The four-slot 256K harness is still undefined.
3. The llama.cpp hybrid MoE path: device slots, slot-map upload of misses,
   cached GPU work first, host-computed misses, then a GPU add before the tail.
   The plan is documented; the graph-level add is the missing piece.

Gate every change with `bench/v41_coder_round.py --dry-run`: identical text and
a median below 165.81 ms. A four-slot result must state aggregate vs per-slot
and the exact concurrency protocol.

## Operational notes

- `Cargo.lock`, `crates/ds4_cuda/` are pre-existing working-tree changes; do
  not commit them as part of this campaign.
- `benchmarks/tilecov/feedback.db` is an untracked `tilecov doctor` artefact;
  this checkout has no tilecov manifest.
- `herdr agent prompt` refused the other working dsh sessions with
  `agent_not_ready`; the progress notice was copied to the repo roots instead.
- No server was left running.

## Resume

The goal is blocked and disarmed. A direct request can resume it:

```text
update_goal action=resume goal_id=goal-d56cf824-68b6-4295-a0d9-6e33840d67fa revision=12
```

or start a new dedicated kernel/four-slot goal. Do not resume the old loop
expecting another cache, prefetch or policy change to close the 4.11x gap.
