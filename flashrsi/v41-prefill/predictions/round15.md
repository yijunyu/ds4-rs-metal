# v41-prefill round 15 -- prediction (written before measuring, 2026-12-06 10:45Z)

## Cause (from round 14)
`decode_runner.rs:2177` auto-sets `DS4_CHUNK_COMMIT_EVERY=2` whenever the prompt
is at or under SAFE_CE2_CAP (3000) and defer is on. `single_buffer_encoder.rs:5808`
warns that any `commit_every != 1` is an INVESTIGATION-ONLY config that PRODUCES
INCORRECT OUTPUT. Round 14's chunked arm then faulted exactly as that warning
describes: "layer 2 COMP region exactly all-zero -- a command buffer silently
faulted", caught by the ChunkZeroFault guard. Nothing in the environment set the
flag; the engine set it on itself. And because the cap is 3000 while this
campaign's prompt is 1019 tokens, every chunked measurement of this benchmark --
rounds 11, 12 and the 414.5 s request round 12 recorded -- ran under it.

## Action
Remove exactly one variable: re-run round 14's test with
`DS4_CHUNK_COMMIT_EVERY=1` pinned explicitly, so the auto-set at 2177 cannot
fire (it only sets the var when `var(...).is_err()`). Everything else identical:
MXFP4 model, DS4_MXFP4_MM_ID=1, DS4_SSD_STREAM=1, DS4_TEST_CHUNK=1, 160-token
synthetic prompt, 24 decode tokens.

## Prediction
- The ChunkZeroFault does NOT fire. This is the claim with teeth: the guard
  fired at layer 2 under commit_every=2, and 1 is the value both the encoder's
  warning and the >SAFE_CE2_CAP reset branch call always-safe.
- With the fault gone the K=1 identity finally resolves, and it resolves as
  byte-identical over the 24 decode tokens: the MXFP4 mm_id kernel matched the
  CPU dequant oracle at rel L2 3.4e-4 in round 11, and the per-token MXFP4 MoE
  was fixed in round 12.
- KPI: unchanged this round, "+0". No KPI is read from a 160-token synthetic
  probe; reading it on the 1019-token benchmark with commit_every=1 pinned is
  round 16's action, and the magnitude claimed there will be "+250".
- falsifiers: the fault still fires at commit_every=1 (then the packing is not
  the cause and the chunk driver has a deeper defect); the run completes but the
  tokens differ (then the chunk driver diverges for a reason of its own, and the
  cause recorded in round 14 is a confound rather than the explanation).
