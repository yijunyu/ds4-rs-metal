# DS4-V4.1-Flash progress notice — 2026-11-11

**Status: blocked at 6.031 tok/s single-slot.** Target 24.8; gap 4.11x.
Pinned: 1019-token prompt, 128 generated, 256K context, 3-run median
165.81 ms, byte-identical output.

## Accepted

- `bench/v41_coder_round.py`: 1019 prompt, 128 generated, 256K, 3 runs,
  warm memcpy slab; ledger `benchmarks/v41/state.json`.
- All 40 Coder layers on GPU (IQ1_M/IQ2_XS expert kernels, top-k merge above
  1024 scores).
- Device index-cache mirror, per-layer raw-KV window, device Q buffer,
  KV-row blit, device attention-split gates. Target-context median improved
  206.79 -> 165.81 ms (4.836 -> 6.031 tok/s, +25%) with identical text.

## Blocking condition

- GPU busy ~106.5 ms/token; `attn_out_chain` ~73 ms, `routed_moe` ~67 ms.
- Target is 40.3 ms/token. Even all-host elimination caps at ~9.8 tok/s.
- `ds4-server` has one GPU worker and no four-slot batching; four-slot
  aggregate is not measured, and the current kernels cap it near ~9.4 tok/s.
- `tile-rs` cannot ingest the hand-written MSL (every kernel reports
  `[0 ops]`; `bounds UNKNOWN`); a tile-DSL port is required first.

## Measured negatives

no-wait mix/project 243.02 ms; LFU wrong output; llama.cpp ClassLRU/CRF
196.65 ms; plan-protected LRU 191.19 ms; fused BF16-round matvec 178.74 ms;
expert prefetch at 256K 182.13 ms; caller-owned pair/sum6 split with deferred
down copy 223.11 ms; routed NR0=8 wrong output. Cache sizes 48/64/72/80/96,
pool bucketing, grouped projections, no-copy experts, Q5 row/simdgroup
changes, pread/memcpy and slab depth were also rejected.

## Next

A hand-written attention-output/routed-MoE kernel rewrite plus real four-slot
batching. The llama.cpp MoE cache design (device slots, slot-map misses,
cached GPU work first, host misses, GPU add) is in `docs/MOE_HYBRID_PLAN.md`.
It needs a graph-level add/CPU miss path and is a multi-round project.

## Artifacts

Harness `1bdea5b`; device mirrors `b896ccf`, `2f72232`, `9c05d2c`; hybrid plan
`79a5d91`; latest `756363a`. No server is running. `Cargo.lock` and
`crates/ds4_cuda` are pre-existing working-tree changes; `benchmarks/tilecov/`
is an untracked `tilecov doctor` artefact.
