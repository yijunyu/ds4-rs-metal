# v41-prefill round 14 -- prediction (written before measuring, 2026-12-06 10:10Z)

## Cause (from round 13)
Rounds 11-12 blocked the KPI on a gate that this repository's own test file
documents as inapplicable. `crates/ds4_metal/tests/chunk_prefill_equiv.rs`
records, for the chunk path at K>1, "the documented fp32 non-associativity
(OFF-vs-per-token cos drops to ~0.77 on these OOD synthetic prompts), which is
NOT a bug and would mask any real signal", and names the chunk path's real
correctness gate as real-prompt coherence, run separately. Round 13 then
measured that both paths reproduce the fixture's own ground truth: the prompt is
fx + fx[:2000], so the answer is fx[2000:], and chunked copies 92 chars of it
verbatim. Round 13 also measured that a verbatim-span gate CANNOT separate the
populations -- known-broken r11 per-token scores 87, known-working r12 per-token
scores 66 -- so the span is a proxy true of both and is not the gate either.

## Action
Run the identity that IS required and has never been run on this model: chunk=1.
`chunk_prefill_matches_per_token` asserts byte-for-byte greedy identity between
the chunked driver and the per-token path, and at K=1 each chunk is one
position, so there is no reassociation to excuse a difference. Under
DS4_GGUF=the MXFP4 model with DS4_MXFP4_MM_ID=1, 160-token synthetic prompt,
24 decode tokens. K=2 and K=4 as INFO only. If K=1 is identical, the chunk
driver is sound, the K>1 divergence is the documented reassociation, the
repository's own coherence gate is met by round 12's verbatim continuation, and
the KPI is read with DS4_MXFP4_MM_ID=1 via kpi_prefill_ms.sh.

## Prediction
- K=1 is byte-identical (24 of 24 tokens). This is the claim with teeth: the
  MXFP4 mm_id kernel already matched the CPU dequant oracle at rel L2 3.4e-4
  (round 11) and the per-token MXFP4 MoE was fixed in round 12, so at K=1 the
  two paths run the same arithmetic in the same order.
- K=2 and K=4 diverge somewhere in the 24 tokens, and that is NOT counted
  against the path.
- KPI: "+250" ms/token saved off 556. Round 12 measured the chunked request at
  414.5 s for prefill + 32 decode against the per-token 1779.6 s; at ~306
  ms/token prefill the reader prints about +250.
- falsifiers: K=1 diverges (then there is a real bug in the chunk driver, the
  KPI stays unread, and the round's cause is wrong); the test cannot open the
  MXFP4 model with DecodeRunner (then the instrument must change and the round
  is inconclusive); the KPI reads under +150.
