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
