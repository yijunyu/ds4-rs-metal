# v41-prefill round 11 -- prediction (written before any code or measurement, 2026-12-05 21:40Z)

## Cause (from round 10's logs)
Every 1019-token prefill of DeepSeek-V4-Flash-MXFP4 logs
`prefill fault (mm_id MoE chain: unsupported quant MXFP4) -- retry via per-token`.
encode_moe_chain_mm_qx_k_auto (deferred.rs) maps only Q8_0/Q2_K/Q4_K/IQ2_XXS
to a kernel_mul_mm_id_* pipeline; the generic bridge library (antirez's older
upstream tree + repo shims) has no MXFP4 mm_id instantiation. The chunked
prefill therefore never runs on this model and the per-token fallback reads
the whole expert set at 271 MB/s (167.7 GB in 634 s, round 10).

Everything else on the chunked path already exists for streaming: the mm_id
chain binds a whole-layer chunk pool (macos.rs chunk_pool_bind: 256 slots,
filled from the LRU first, misses from disk), so each layer's experts are read
ONCE per chunk instead of once per token.

## Action
1. New bridge shim benchmarks/ds4_msl/bridge_shims/dsv4_mul_mm_id_mxfp4_f32.metal:
   a private block_mxfp4 layout (1 B E8M0 + 16 B nibbles / 32 values), the E2M1
   value table and E8M0->f32 exactly as antirez's V4.1 moe.metal, and one
   instantiation of the existing kernel_mul_mm_id template, nl = 2, the same
   as antirez's own V4.1 `kernel_mul_mm_id_mxfp4_f32`.
2. deferred.rs kinfo: MXFP4 => ("ds4_kernel_mul_mm_id_mxfp4_f32", 32, 17).

## Gates before the KPI is read
- the build compiles the shim (MSL compile is at load: the server must reach
  "model ready");
- the server log no longer prints the MXFP4 prefill fault;
- greedy continuation after the 1019-token prompt matches the per-token path
  on its first tokens (a mismatch is a correctness failure, not a speed result).

## Prediction
- direction: up
- reasoning: per layer ~3.4 GB of experts, ~27% already in the 69-slot LRU,
  the rest preaded in stripes; at the drive's ~0.9 GB/s that is ~110-130 s of
  reads for 43 layers, plus chunk compute -> prefill ~150-260 s, i.e. 147-255
  ms/token, against 620 ms/token now.
- recorded magnitude (signed, checkable): "+300" ms/token saved (the floor:
  prefill <= 260 s). The 409 target (150 s) is within reach only if the pool
  fill runs at the drive's full rate.
- falsifiers: a further unsupported-quant fault on the chunked path (then the
  round is inconclusive on speed and names the next gap); prefill > 260 s;
  a token mismatch against the per-token path.


## Observed (2026-12-05 21:40-22:14Z)

Kernel: the shim compiles (offline xcrun metal on the generated bridge source:
0 errors, both symbols present) after two fixes found on the way -- a new shim
file does not re-run build.rs (touch it), and the chain also looks up the _f16
variant for the down projection (added). tests/mxfp4_mm_id_oracle.rs against
the CPU dequant oracle, K=40 positions x 6 experts, real tensors:
  layer 0: rel_l2 3.489e-4, worst position 3.741e-4, nonzero 163840/163840
  layer 5: rel_l2 3.441e-4, worst position 3.730e-4, nonzero 163840/163840
(run with DS4_SSD_STREAM=1 DS4_SSD_STUB=0 DS4_SSD_CACHE_GB=1).

End to end, same server binary, same 1019-token prompt, greedy, 32 tokens:
| path | first token | text | request (prefill + 32 decode) |
|---|---|---|---|
| per-token (DS4_PREFILL_PERTOKEN=1) | " to" | " to the ice sheets themselves had moved across the whole landscape, ..." | 634.6 s |
| chunked (new MXFP4 mm_id) | " sheet" | " sheetsheetsheet..." x32 | 320.8 s |

The MXFP4 prefill fault is gone and the chunked path runs (2 chunks x 43
layer pool fills; after the first layer the fills run at 20-28 GB/s, i.e. from
page cache), about 2x faster end to end -- but its output is WRONG from the
first token. The mm_id kernel matches the oracle, so another stage of the
chunked prefill is wrong for this model (candidates, unmeasured: half
staging of the routed mid, the attention/compressor/indexer chunk kernels at
this geometry, the hash-routed layers).

GATE FAILED: no KPI is read from a wrong output. The mapping is now opt-in
(DS4_MXFP4_MM_ID=1); by default the bail keeps the correct per-token
fallback, so serving is unchanged from before the round.
Verdict: inconclusive on speed (the ~2x is not admissible), correctness
failure on the chunked path. Next: localise the first diverging layer
(per-layer chunk-vs-per-token diff; DS4_CHUNK_HALF_CHECK / attn_split_probe
capture points already exist).
