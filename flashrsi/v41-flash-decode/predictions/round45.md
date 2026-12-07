# Round 45 prediction (written 2026-12-07 05:46Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
Round 44's best arm is 471 ms/call wall against 284 ms GPU-busy: ~187 ms/call of host time
with the GPU idle. Step 2 of DEVICE-RESIDUAL (overlap the next layer's encode with chain B)
is a restructure of the ~1900-line layer loop; before paying for it, find out what the
187 ms actually is.

## Action (diagnostic, no behaviour change)
New cost line ds4-cost-host: encode / upload / readback / allocation / drain time and counts
per call. One arm of the round-44 default config (CHAIN_B_DEVICE_IN on), binary
ds4-server-r45, quiet-gated. Output must stay b3d28506bea89b19.

## Prediction
- encode_ms (open -> commit across all buffers) is the largest named term, 60-120 ms/call;
  upload + readback + alloc together < 25 ms/call.
- if instead alloc or upload is > 40 ms/call, that is a cheaper lever than the restructure
  and round 46 goes there.
- C4 within the round-44 B band (8.2-8.4) if the window is similar.

## Observed (2026-12-07 05:50-05:57Z; two single-arm runs, both b3d28506bea89b19)
Run 1 (ds4-server-r45): C4 8.806, 449.3 ms/call, 277.8 ms GPU. Per-call host terms (avg of
the last 100 calls): encode 87.6 ms, UPLOAD 77.3 ms (2662 uploads, 1.92 GB), drain 53.8 ms,
readback 4.7 ms, alloc 3.2 ms.
Run 2 (r45b, DS4_V41_UPLOAD_HIST=1 + first-sight backtraces): C4 8.164. Upload volume by
(length, site), per call:
| len | site | n | MiB | source |
|---|---|---|---|---|
| 20971520 | indexer_score | 32 | 640 | weight_buffer <- encode_matmul_plain <- indexer_encode_select |
| 3932160 | attn_project | 128 | 480 | weight_buffer <- encode_matmul_plain <- encode_router_select (wide dev chain) |
| 10485760 | compressor | 28 | 280 | weight_buffer <- encode_matmul_plain <- compressor_publish |
| 3932160 | routed_moe | 32 | 120 | weight_buffer <- encode_router_select (host chain B) |
| ~2.09 MB | attn_project / attn_out_chain | 80 | ~180 | encode_gather_kv (KV rows, real per-step data) |

Reading: the prediction was wrong about the ranking. Upload is nearly as large as encode,
and ~1.5 GB/call of it is WEIGHTS: BF16 router / indexer / compressor matrices are widened
to F32 once (the `widened` cache) but the widened vector is heap memory outside every
registered mapping, so weight_buffer copies it into a pooled upload buffer on EVERY bind.
Verdict: diagnostic, prediction falsified (upload > 40 ms/call) -> round 46 is the cheaper
lever: one kept Metal buffer per widened vector.
