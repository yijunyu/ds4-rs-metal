# Round 34: BATCH_ATTN_OUT — batch O_proj across slots within chain_a

## Cause
The batched walk shares no weight traffic on the attention output projection.

## Evidence
Config D's chain_a encodes every slot's attention output pipeline per-slot
into one carrier CB per layer:
  slot 0: attention → rope → low-rank → O_proj → HC → norm → router
  slot 1: attention → rope → low-rank → O_proj → HC → norm → router
  ...

The O_proj is `encode_matmul_plain(bw, bk, 8192, 7168, lbuf, bbuf)` at Q5_K.
Weight: 8192 × 7168 × 0.6875 = 40.4 MB/layer. For 4 slots: read 4× = 161.6 MB/layer.
An N-row matvec (`encode_matmul_plain_n`) reads the weight ONCE for all N tokens.

Round 31 cost census (4-slot, step=524ms):
  chain_a carrier: 365ms wall (40 layers, batch projs + per-slot attn + output)
  routed_moe:      110ms wall
  shexp:            31ms wall
  moe_tail:         18ms wall

The per-additional-slot overhead is 85ms (524−270=254ms for 3 extra slots).
O_proj accounts for 40.4 of ~74 MB per-slot chain_a reads = 55%.
chain_a per-slot work is ~60% of per-slot overhead (the rest is MoE).

## Mechanism
Reorder the chain_a encoding for 4-slot decode (gated by DS4_V41_BATCH_ATTN_OUT=1):

  Phase 1 (per-slot): attention → rope → low-rank → lbuf[slot]
  Blit copy: lbuf[0..N] → stacked_low buffer
  Phase 2 (batched): encode_matmul_plain_n(bw, bk, 8192, 7168, stacked_low, stacked_block, N)
  Phase 3 (per-slot): HC_expand(stacked_block at offset) → mix_norm → router

All in ONE carrier CB, one commit, one wait. Zero extra CBs. The GPU reads
O_proj weights once instead of four times.

## Predicted
O_proj savings: 3 × 40.4 MB × 40 layers = 4.84 GB fewer weight reads.
At ~100 GB/s effective Q5_K bandwidth: ~48ms savings.
4-slot step: 524ms → ~476ms.
C4: 7.63 × (524/476) ≈ 8.40 (10.1% improvement).
Byte-identical: the batched matvec computes the same result.
SHA must match round 31 (3ceb315f497c489b at 1-slot).

Conservative estimate (200 GB/s effective): 24ms savings, C4 ~7.99.
Optimistic estimate (50 GB/s effective): 97ms savings, C4 ~9.19.

## Risk
1. The reordered encoding changes compute-encoder ordering within the CB.
   GPU correctness requires each encode to create an implicit barrier.
   Mitigation: Metal guarantees barriers between compute encoders.
2. The blit copy (128 KB device-to-device) adds a small overhead.
   At GPU memory bandwidth this is <0.01ms.
3. The per-slot HC_expand reading from an offset within stacked_block
   requires encode_hc_expand to support a bbuf offset parameter.
4. The batched N-row matvec might have slightly different numerical
   results from the per-row version. Mitigation: encode_matmul_plain_n
   uses the same kernel as the per-row version, just with n_tokens > 1.
5. If chain_a's internal buffer management (upload cursors, recycling pool)
   doesn't support the reordered encoding, the encoding might fail.
   Mitigation: the out_buffer pool recycles at commit/wait boundaries.

## Status
Code complete (bridge + step, 0 errors 165 warnings). Byte-identity test and
ABBA benchmark deferred: 128 GB M1 Ultra with EXPERT_CACHE=96 leaves <200 MB
free after model load, making USB-backed 4-slot prefill infeasible (>2h for
warmup+control alone). Measurement needs a session with lower memory tenants.
