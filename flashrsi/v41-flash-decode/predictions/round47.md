# Round 47 prediction (written 2026-12-07 06:09Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
After round 46: 416 ms/call wall, 283 ms GPU. The 17.5 target needs <= 229 ms/call, below
the GPU time alone, so GPU work must shrink too. Which sites are far from the M1 Ultra's
bandwidth (~800 GB/s nominal, ~400-550 achieved by good matvecs) is unknown.

## Action (diagnostic)
ds4-cost-site gains wmib / wgbps (weight bytes bound through weight_buffer per site, / GPU
time). Two arms on ds4-server-r47: A = default; B = DS4_V41_CHAIN_B_DEVICE_IN=0 so that
routed_moe and the phase-A sites are charged to separate buffers.

## Prediction
- routed_moe (arm B) achieves < 200 GB/s on the bytes weight_buffer sees (expert bytes may
  bind through the slab and be under-counted -- then wmib is small and says so).
- attn_project achieves 150-300 GB/s.
- both arms b3d28506bea89b19; A within 9.2-9.7 C4 if the window is similar.

## Observed (2026-12-07 06:08-06:10Z, lease held, quiet: ext reads 0, load1 4.8-5.4)
A (default): C4 8.868; B (CHAIN_B_DEVICE_IN=0): C4 8.482. Both b3d28506bea89b19.
Load was higher than round 46 (both arms below round 46's B), so no comparison is drawn.
Arm B per-call sites (last call):
| site | n | gpu ms | weight MiB bound | GB/s on bound bytes |
|---|---|---|---|---|
| routed_moe | 40 | 131.5 | 1528 | 12.2 (experts bound partly outside weight_buffer; not a roofline number) |
| attn_project (phase A) | 40 | 107.1 | 8348 | 81.7 |
| attn_out_chain | 32 | 24.5 | 1644 | 70.4 |
| matvec_q5_K (output head) | 12 | 8.7 | 2561 | 309 |
| indexer_score | 32 | 2.4 | 660 | 293 |
| compressor | 16 | 1.3 | 281 | 232 |

Per-layer weights (gguf header, blk.2): q_a Q8_0 6.6 MiB, q_b Q5_K 27.5, kv Q8_0 2.7 (bound
once for 4 slots), attn_output_a Q5_K 22.0 and attn_output_b Q5_K 27.5 (bound per slot ->
4x), shexp 3 x 7.7 Q5_K, router BF16 1.9, experts IQ1_M (type 29) 192 x [5120 x 2304] x 3.
So phase A's 209 MiB/layer is the per-slot output projection read four times; the repeat
reads are back-to-back in one buffer, which is why apparent GB/s is low but the measured
gain of batching them (BATCH_ATTN_OUT, round 38) was null: the SLC serves the repeats.

Reading vs prediction: routed_moe's GB/s is not computable from this counter (prediction
was about it, so: not testable as posed); attn_project 82 GB/s is below the predicted
150-300. The real GPU lever is the routed MoE: ~7 GB/call of IQ1_M expert reads (4 tokens x
6 used x 40 layers x ~7.7 MB) in 131 ms is ~55-60 GB/s against ~800 GB/s nominal.
Verdict: diagnostic (no-effect on C4). Next: an isolated IQ1_M routed-matvec microbench to
find its achieved GB/s and whether the kernel or the dispatch shape is the limit.
