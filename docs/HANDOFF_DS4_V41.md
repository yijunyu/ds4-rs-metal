# Handoff: DeepSeek-V4.1-Flash Coder decode campaign

Date: 2026-11-12. Repo: `/Users/yijun/ds4-rs-metal`, branch `v41-flash`.
Campaign contract: `flashrsi/campaign.json`. Round history: `flashrsi/history.jsonl`.

## Objective

Raise warm single-slot decode from 6.031 tok/s to the recorded llama.cpp
**24.8 tok/s** on the six-shard GSQ-RCO Coder export at 256K, byte-identical,
and measure the four-slot end-to-end serving rate against the reference's 17.5.

**Current accepted state**

| KPI | value | how |
|---|---|---|
| single-slot decode | **7.331 tok/s, 136.41 ms/step** | best measured, reproduced at 7.234 (-1.3%) |
| four-slot serving | **6.621 tok/s over 77.3 s** | prefix reuse on; 3 identical batches |
| gate | byte-identical | `b3d28506…` on the pinned fixture |

24.8 is not reached. The gap is 3.4x, and every structural lever has been
tried and either rejected or exhausted; see "What is actually left". The
last stable figure before the fast phase banked 7.331 was 6.359 at 157.25 ms.

## Reproduce

```bash
cargo build --release -p ds4_server --features metal

python3 bench/v41_coder_round.py --probe        # 3.5 min: fast (<175 s prefill) or slow
python3 bench/v41_coder_round.py --dry-run      # pinned single-slot round
python3 bench/v41_coder_round.py --ab DS4_V41_EXPERT_CACHE=72   # paired A/B, writes nothing

python3 bench/v41_slots.py --json                # four-slot (cache on: DS4_V41_PREFIX_CACHE=1)
python3 bench/v41_prefix_selftest.py             # repeat/extend/different, cache off vs on
python3 bench/v41_prefix_selftest.py --slots     # two four-slot batches must agree
python3 bench/v41_census_check.py                # served structure vs a baseline
python3 bench/v41_kernel_census.py               # per-kernel dispatches vs a baseline
```

Protocol: 1019-token prompt, 128 generated, ctx 262144, one warm-up + 3 runs,
warm memcpy slab, `DS4_V41_SLAB_PREAD=0`, **96-slot expert cache** (owner
amendment 2026-11-12), model `/Volumes/Data/coder/IQ2_XXS`.

**The machine swings 10-20%.** Prefill is the probe: ~157-160 s is fast,
~186-197 s is slow. `coder_kpi` is the BEST measured and the reader rejects any
round slower than it, so a slow phase cannot overwrite a good sample. Prefer
`--ab` for comparisons when the phase is unclear.

A reference `llama-server` (`-ngl 99`, same export, `:8017`) is restarted by
something outside this session within ~30 s of a kill; it sits idle at 3.2 GiB
wired. The old instance held 78 GiB and warmed this model's pages, so killing it
made rounds colder, not faster. Do not fight the restarter.

## What landed this campaign

1. **llama.cpp's q5_K algebra** (`ds4_laguna_q5_K_matvec_fast_f32`): min term
   hoisted to `dmin*sm*sum(y)`, scale applied after the `q*y` sum. 1.88x on the
   grouped stage; text identical. This is what moved 6.031 -> 6.246.
2. **The same algebra on every plain Q5_K matvec** (`encode_matmul_qk`), which
   with (1) gave 160.11 ms and the 6.246 banking.
3. **One dispatch for the eight grouped attention-output matvecs**, plus a group
   index so the loop and one-shot paths share one kernel.
4. **BF16 round fused into the q5_K epilogue** (`..._fast_r_f32`): dispatches
   2689 -> 2447 (-242), 146 cbs unchanged, text identical on both readers. Its
   timing is still unbanked (the machine went slow before it could be measured).
5. **Cross-request KV prefix reuse** (`DS4_V41_PREFIX_CACHE=1`): four-slot
   serving 0.664 -> 6.188 tok/s, 4/4 byte-identical. `V41State` clones, the
   engram replays, and the **device** rings are snapshotted/restored --
   `tests/v41_prefix_rings.rs` covers that round-trip. The template-aware split
   makes `A` reusable by `A + tail` (218 s -> 8.4 s).
6. **Instruments**: `--probe`, `--ab`, the served census
   (`DS4_V41_CB_CENSUS=1`), `v41_census_check.py`, `v41_kernel_census.py`,
   `v41_prefix_selftest.py`, and a strict no-regression ledger guard.

## What is actually left

- **B-way decode** (`docs/V41_NTOKEN_SCOPE.md`) is a kernel refactor, not a host
  change: four HC/project/output kernels and their arg structs hardcode one row.
  Prize at B=2 is ~14 ms of GPU per pair; it does not help the single-slot KPI.
- **Host dataflow** (the 44 ms drain) is not recoverable wait-by-wait: removing
  the project wait on 32 layers measured 160.17 vs 160.11. It needs device-
  resident stage outputs, i.e. the same rewrite.
- **Merging submissions is rejected**: project+attention+output+router in one
  buffer measured 182.16 ms against 138.45 with it off, back to back. A longer
  buffer delays the GPU start by more than the saved commits; the census's
  drain drop was real and irrelevant.
- **The MoE slot map is rejected by measurement**: the expert cache hits 90%
  (216 hits / 24 misses, 0.199 GiB slab), so host-computed misses would trade
  ~10 ms of copy for ~20 ms of CPU matvec. The all-CPU path measures 0.362 tok/s.
- **The single-slot 24.8 target** needs ~40 ms/step against a 78 ms GPU busy and
  ~30 ms of encode; that is kernel parity on `routed_moe` (31 ms) and
  `attn_out_chain` (26 ms), not a knob.
- **Ascend**: the harness shape is already mirrored in `crates/ds4_ascend`
  (`DecodeRunner`/`DecodeSession`, server seam), but the V4.1 kernel set exists
  only in `mlir_to_msl.rs`; `mlir_to_pto.rs` has no deepseek41/laguna emitters,
  and `ds4_ascend` implements DS4-Flash, not V4.1. "The same kernels from the
  same tile-rs sources" is the missing piece, not the harness.

## Do not repeat

no-wait mix/project (243 ms; and per-wait removal is neutral), LFU/ClassLRU/CRF
expert policies, plan-protected LRU, fused BF16-round *inside* the old naive
matvec (178.74 ms -- the epilogue on the FAST kernel is fine), expert prefetch,
caller-owned pair/sum6 split, routed NR0=8 (wrong output), NSG=4 or NR0=1/4 on
the fast kernel (noise or worse), 96-vs-72 comparisons in a slow phase (they are
indistinguishable), and any absolute claim taken without a phase probe.
