# Round 11 prediction (written 2026-11-24, BEFORE measurement)

Policy: claude-opus-5.5. Single slot, bench/v41_slots.py --slots 1 --tokens 32
--no-warmup --dry-run, pinned 1019-token prompt, DS4_V41_COST=1.

Candidate (config, no new code): D = the trio (EXPERT_CACHE=0 MOE_SLAB=0
PIN_WINDOWS=1 DEVICE_ROUTE=1) + DS4_V41_MERGE=1 DS4_V41_PHASE_ATTN_OUT=1
DS4_V41_PHASE_ATTN_HEADS=1: the existing chain flags put the project, the
attention and the output chain in one buffer per layer; the router + MoE keep
their device-route submission.

Cause (row 207): ~231 submissions a token remain, ~5.8 a layer, each costing
~0.22 ms of host round trip.

Prediction (D vs C = trio, order C/D/D/C after a warm-up):
- Text identical (3ceb315f497c489b). If not, the chain flags are wrong at N=1 on
  this export and the round stops there.
- Submissions per token 231 -> 110-150.
- Decode step down 8-15% (80-120 fewer submissions x ~0.22 ms).
- The flags are off by default because "the chain cut the count and lost the
  clock" on an earlier arm; if the step does not fall, that finding still holds
  on the device-route path.
