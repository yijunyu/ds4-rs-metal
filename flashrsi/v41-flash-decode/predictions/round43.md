# Round 43 prediction (written 2026-12-07 05:20Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
DEVICE-RESIDUAL.md: on the 32 non-settling layers decode_step_batch still waits twice per
layer -- once on the phase-A carrier so phase B can read after_attn / ffn_split / ffn_norm
on the host, and once on the batched chain B, which re-uploads exactly those vectors.

## Action
DS4_V41_CHAIN_B_DEVICE_IN=1 (opt-in): when every slot's phase A rode the one open carrier
and left AttnAfterBuffers on the device, encode the batched chain B (router from the device
ffn_norm, routed MoE reading the device activation -- new encode_routed_moe_core_x arm --,
blit-stacked inputs for the wide shared expert, add2, BF16 round, hc expand) into that same
carrier; one commit + one wait per layer. Phase B then uses the pre-computed results.
Binary ds4-server-r43; A = round-42 default (TOPK_FUSED + BATCH_INDEXER on), B = A + flag.
ABBA behind the per-arm quiet gate.

## Prediction
- cbs/call 184 -> ~152 (the 32 chained layers lose their separate "routed_moe" buffer).
- ms/call -20..-40 at round-41/42 latency; C4 +5..+10% over A.
- byte identity b3d28506bea89b19 (same kernels on the same bytes; only the transport
  changes -- device buffers instead of host round-trip copies of the same floats).
- falsifiers: cbs/call does not fall by >= 25 (path not taken); any sha change (a
  stacking offset or length is wrong); B - A < +2% on clean pairs.

## Observed (2026-12-07 05:17-05:24Z, lease held, every arm started quiet: ext reads 0, no other ds4-server, load1 2.9-3.5)
| arm | flags | C4 | batch wall | ms/call (512 steps) | cbs/call |
|---|---|---|---|---|---|
| 1 | A | 7.270 | 73.2 s | 544.1 | 184.0 |
| 2 | B | 7.734 | 69.0 s | 511.3 | 152.0 |
| 3 | B | 7.891 | 67.7 s | 501.1 | 152.0 |
| 4 | A | 7.515 | 70.9 s | 526.4 | 184.0 |
All four byte-identical, b3d28506bea89b19.

Reading:
- mechanism exactly as predicted: cbs/call 184 -> 152 (-32, one per chained layer), and
  byte identity holds, so the blit-stacked device inputs equal the host-uploaded ones.
- B beats A in both pairs: +6.4% (1/2) and +5.0% (3/4); ms/call -33 and -25.
  Inside the predicted +5..+10% (lower half).
- the window was again slow for both (host load ~3-4; A 7.3-7.5 vs 8.6-8.8 in rounds 38-39),
  so no arm reaches the 9.236 best.

Verdict: improved (lever), best C4 unchanged at 9.236. Both pairs are one window; per the
second-setting rule it stays opt-in until one more pair in a different window confirms it.
Next: confirm in another window (or fold into round 44's A/B as the new baseline), then
default-on; then the 8 settling layers and the remaining per-layer chain-B wait.
