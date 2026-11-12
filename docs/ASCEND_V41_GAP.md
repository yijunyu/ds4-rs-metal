# V4.1 on Ascend: what exists, what does not

Answering "why can't ds4-rs-ascend run the same kernels from the same tile-rs
sources as ds4-rs-metal". Checked against the `ascend-rs-priv` checkout next to
this one (tile-rs + `crates/ds4_ascend`). Counts are grep hits in the emitter
sources, not a claim about the runtime path.

## The emitters are one-sided

`crates/rustc_codegen_tile/src/mlir_to_msl.rs` has **1153** `emit_*_msl`
functions and explicit registrations for the V4.1 (`LAGUNA_KERNELS`) set. The
PTO emitter has none of the V4.1-specific families:

| family | `mlir_to_msl.rs` | `mlir_to_pto.rs` |
|---|---:|---:|
| `laguna` (q5_K/q4_K/q6_K/q8_0 matvecs, attn decode GQA, qkvg, head rope) | 399 | **0** |
| `dsv41` (engram add, rope/quantise and friends) | 36 | **0** |
| `hc_expand` / `hc_split` (hyper-connection expand, sinkhorn, weighted sum) | 41 / 24 | **0 / 0** |
| `indexer` (score, top-k, weighted sum) | 43 | 2 |
| `compressor` (KV publish path) | 8 | **0** |
| `engram` | 7 | **0** |
| `iq1_m` / `iq2_xs` (Coder and UD experts) | 2 / 3 | **0 / 0** |
| `iq2_xxs` | 50 | 30 |

So there is no PTO/AscendC code to run for the load-bearing V4.1 kernels. This
is not a harness gap; it is a missing lowering.

## The engine is at a different model and a different coverage point

`crates/ds4_ascend/src/lib.rs` already mirrors the metal shape -- `DecodeRunner`
/ `DecodeSession`, the `ds4_server` seam, CPU delegation per op -- so the
harness lesson has been taken. What it implements is **DS4-Flash**, not V4.1.
`grep v41|deepseek41` finds only `ds4_engine`'s GGUF/engram helpers, never an
Ascend dispatcher arm. Its offload seams are three generic ones (`rms_norm`,
`matvec_q8`, `matvec_mx4pk`, plus per-chip expert routing); attention is
CPU-side. There is no compressed-KV, indexer, engram or HC arm to attach a V4.1
kernel to.

## What does not transfer from the metal harness

- **Unified memory.** Metal binds weights no-copy from the mmap window; Ascend
  needs explicit HBM and DMA. The 44 ms "drain" and the 0.3 ms-per-wait pricing
  have no Ascend analogue, and neither do the 128-row device KV ring or the
  prefix-cache ring snapshot (`window_snapshot`/`window_restore`); an Ascend
  equivalent is an HBM-to-HBM copy.
- **Command buffers.** 146 of them with per-CB `GPUStartTime/EndTime` are the
  whole census. Ascend needs ACL streams and its own instrumentation (per-kernel
  time, DMA/compute overlap, AI-core occupancy).
- **Kernel shape.** `simd_sum`, 32-lane sub-block splits and one-row-a-simdgroup
  mappings do not lower to Cube/Vector tiling; a V4.1 Ascend matvec is a
  different kernel, not a translation.
- **The hand-written part.** The fastest metal kernels in this campaign
  (`handwritten_v41/v41_ext.metal`: grouped, fast-algebra, fused-round q5_K) are
  outside the emitter entirely. A pure emitter port would reproduce neither
  their shape nor their speed without hand AscendC equivalents.

## What transfers, and the order to build

The method transfers, and it is most of the value: pinned protocol, byte-
identity gate, best-measured ledger, phase probe, census-before-optimising,
one mechanism a round, `--ab`, and the rule that a slow machine cannot overwrite
a good sample.

The porting order that follows from the metal campaign's own ranking:

1. **PTO emitters for the LAGUNA kernel set**, starting with the expert
   pair/sum6 and q5_K matvecs -- the two sites that hold 60% of the metal GPU
   time.
2. **A V4.1 chain in `ds4_ascend`**: compressed KV, indexer, engram, HC. Without
   it there is nowhere to attach kernels; piecemeal offload reproduces the host
   round-trip wall this campaign spent 45 ms fighting.
3. **An Ascend census** equivalent before optimising anything: per-kernel time,
   DMA vs compute, occupancy.
4. **Its own reference target.** llama.cpp's 24.8 is a Metal per-request number;
   Ascend needs a target measured on Ascend.

Nothing here says the port is blocked forever. It says the missing artifact is
the V4.1 lowering and the V4.1 chain, not the harness -- and that the metal
campaign's numbers are a map of where to look, never a budget to expect.
