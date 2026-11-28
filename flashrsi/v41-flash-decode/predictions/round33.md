# Round 33: HOST_MOE_TAIL — bf16 round + hc_expand on the host

## Cause
Per-layer moe_tail CB submission overhead: 40 CBs, 18ms wall (1ms GPU, 16ms host).

## Evidence
Round 31 warm cost census (step 524ms, cbs=332):
  moe_tail:      40 CB, wall=18ms, gpu= 1ms, host=16ms

The GPU work in moe_tail is two kernels:
  1. bf16_round: round n_embd floats to bf16 precision (n_embd=7168, 4 slots → 28672 floats)
  2. hc_expand: fold block into HC residual using ffn_split (4 × 28672 = 114688 floats)

Both are elementwise operations. The GPU does them in 1ms; the remaining 16ms
is pure CB submission overhead (create CB, commit, wait, readback).

Round 32 attempted to merge moe_tail into the routed_moe CB, but encoding the
shared expert inside the same CB caused a catastrophic 100x GPU regression.

## Mechanism
Replace `bridge.round_then_expand_n(...)` with a host-side Rust implementation.
The host already has the inputs in `slab_block`, `slab_attn`, `slab_split` as
Vec<f32>. The two operations are:

1. bf16_round: for each f32, round to nearest bf16:
   `let bits = val.to_bits(); let rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000; f32::from_bits(rounded)`

2. hc_expand: for each token t and head h in 0..n_hc:
   - split_weights = ffn_split[t * mix_hc + ...] (the HC mix coefficients)
   - residual[t][h][d] = after_attn[t][h][d] + split_weight * block[t][d]
   (This is `kernel_dsv4_hc_expand_round_4` doing a weighted scatter.)

Expected host computation time: ~100μs for 4 tokens (28672 bf16 rounds + 114688
multiply-adds), far less than the 18ms GPU path.

## Predicted
moe_tail: 40 → 0 CBs.
Total CBs: 332 → 292 (-40).
Host savings: 40 × ~0.4ms (per-CB overhead) = 16ms.
Added host compute: ~0.1ms.
Net savings: ~16ms per step.
4-slot step: 524ms → ~508ms.
C4: 7.63 × (524/508) ≈ 7.87.
Byte-identical: depends on bf16 rounding precision match with GPU kernel.
SHA must match 3ceb315f497c489b (1-slot) for byte-identity.

## Risk
1. The bf16 rounding may not match the GPU kernel's rounding exactly, causing
   byte non-identity. Mitigation: compare output SHA with control.
2. The hc_expand kernel may have subtleties beyond the simple description above
   (e.g., clamping, specific index patterns). Mitigation: read the kernel source
   and match exactly.
3. If host compute takes longer than expected (e.g., due to cache pressure from
   the 27 GB expert cache), the savings may be smaller. The host does ~450 KB
   of reads/writes for 4 tokens, which fits in L2.
