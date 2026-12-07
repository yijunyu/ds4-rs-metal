# Device-resident residual across layers -- design note (2026-12-07, before any code)

## Why
Round 41's best step (9.236 C4, 428.6 ms/call, 277.9 ms GPU-busy, 184 CBs) still spends
~150 ms per call off the GPU. decode_step_batch waits twice per layer:
- phase A: one commit + wait on the layer's carrier (attention, output chain, router),
  then host readbacks of block / after_attn / ffn_split / ffn_norm per slot;
- phase B: the batched chain (routed MoE + tail) commits and waits, and the tail's
  (moe_block, next_residual) come back as HOST vectors: residuals[i] = next_residual,
  pres[i] = ffn_split[..hc].
The next layer's HC mix + project re-uploads residuals[i] and pres[i]. 40 layers x 2 waits
= ~80 host round trips per call; at ~0.6-1.2 ms each that is most of the 150 ms.
Upper bound if every host gap vanished: 4 / 0.278 s = 14.4 C4 (target 17.5 also needs
GPU-side cuts; routed_moe is 131 ms of the 278 ms GPU).

## Smallest first step
Keep next_residual and the HC split on the device across the phase B -> phase A boundary
of NON-settling layers only (need_host == false, no compressor/indexer, not engram):
1. MoE tail writes next_residual into a per-slot device buffer it also returns (the host
   copy stays, read lazily only when a tap or a settling layer needs it).
2. hc_mix_norm_then_project(_batch_open) gains a device-input arm: bind the per-slot
   residual / pre buffers instead of uploading host vectors.
3. phase B's chain no longer waits on those layers; it commits and the next layer's
   phase A encodes behind it on the same queue (serial order keeps it correct).
Gate DS4_V41_DEVICE_RESIDUAL=1; byte identity b3d28506bea89b19 is the correctness gate.

## Open questions to settle by reading code before writing any
- Which host consumers of next_residual / ffn_split exist on non-settling layers besides
  tap (router fallback? hc_sum_norm at the end?).
- Whether DEVICE_ROUTE already keeps the selection on the device for every layer in D.
- Whether the upload pool / out pool recycling assumes a wait per layer (comments say the
  phase-A wait "clears the upload cursor").

## Findings (04:35Z)
- need_host = !merge || capture || !merge_fuses || host_settle_on_attention(il, pos), and
  host_settle_on_attention = kv_source(il) || scores_published_rows(il). Under config D the
  cost log reads batch_chain_a_layers=32, batch_chain_b_layers=40: 8 layers settle on the
  host (the compressor / indexer layers), 32 do not.
- On the 32 non-settling layers both waits are still taken: phase A's carrier wait exists
  so phase B can READ block / after_attn / ffn_split / ffn_norm and the router selection on
  the host, and phase B's chain uploads them again. So the first step is narrower than
  above: on a non-settling layer hand phase B the phase-A DEVICE buffers (AttnAfterBuffers
  already exists: "attn_after: Option<AttnAfterBuffers>" in SlotPhaseA) and drop phase A's
  wait; phase B then keeps its one wait. That halves the waits on 32 of 40 layers
  (~32 round trips/call).
- Prediction for that step (to be restated in round 43's file): cbs/call unchanged,
  ms/call -20..-40 at round-41 latency, C4 +5..+10%.
