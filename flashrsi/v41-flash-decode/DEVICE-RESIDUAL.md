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
