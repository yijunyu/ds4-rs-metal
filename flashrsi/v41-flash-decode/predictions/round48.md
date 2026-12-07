# Round 48 prediction (written 2026-12-07 06:15Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
Round 47: routed MoE is 131 of 283 GPU ms/call and reads its experts at ~55-60 GB/s. Whether
that is the dequant kernels' own rate (FORMAT) or how the step drives them (WRAPPER) is
unmeasured for this export's recipes (IQ1_M triple on 14 layers, IQ2_XXS/IQ1_M mixes, IQ2_XS).

## Action (diagnostic, no engine change)
1. moe_bandwidth_microbench: the plain read ceiling on this M1 Ultra.
2. v41_moe_isolated_rate (now takes DS4_BENCH_MOE_LAYER) on layer 0 (IQ1_M x3), layer 10
   (IQ2_XXS x3) and layer 39 (IQ2_XS x3): the two production kernels alone, GPU time.
Run behind the lease (held by v41-prefill until 10:11Z at writing; the watcher waits).

## Prediction
- read ceiling 450-650 GB/s.
- isolated IQ1_M rate 60-120 GB/s (FORMAT-bound: within 2x of the served ~55-60);
  IQ2_XXS and IQ2_XS within the same band.
- if the isolated rate is >= 200 GB/s instead, the excess is the wrapper (dispatch shape /
  per-slot n_tokens=1 calls) and the next lever is in encode, not in the kernels.
