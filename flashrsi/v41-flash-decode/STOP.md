# v41-flash-decode: closed 2026-12-07 -- the model is retired

User decision 2026-12-07: retire DeepSeek-V4.1-Flash; Inkling-2-Small is expected to be as capable (user judgement, not a measurement in this repo).

## Final state
- KPI C4 (four-slot served decode, pinned 1019+128 Coder IQ2_XXS protocol, byte-identical
  b3d28506bea89b19): best 9.619 tok/s (round 46) against a 17.5 target = 55.0%.
- Rounds 1-47 recorded in sim.json; round 48 (isolated per-recipe MoE kernel rate) was
  predicted (predictions/round48.md) but never measured: the ultrahub device was leased and
  busy (load 10-11, ~500 MB/s external reads) by v41-prefill from 06:12Z until the closure.
  It is recorded as not run, not as a result.

## What carried the last 4 rounds (re-usable outside this model)
- Round 43-44 CHAIN_B_DEVICE_IN: keep phase-A outputs on the device for the batched MoE
  chain; one commit+wait per layer instead of two. cbs/call 184 -> 152, +5.0..+9.8%.
- Round 45-46: an upload histogram with first-sight backtraces found BF16 weights widened
  to F32 on the host and then re-uploaded on EVERY bind (heap vectors outside the
  registered mappings): ~1.5 GB/call. One kept Metal buffer per widened vector:
  +10.7/+16.2%. Lesson: measure host time by category before restructuring for overlap.
- Round 47: after that, GPU time (283 ms/call) alone exceeded the target's budget
  (229 ms/call); the routed MoE (IQ1_M/IQ2 experts) ran at ~55-60 GB/s of an ~800 GB/s
  part, the open GPU lever if this engine is ever revived.

## Left as is
- DEVICE-RESIDUAL.md step 2 (residual kept on the device across layers): designed, not built.
- Code levers are default-on and byte-identical; nothing is reverted.
