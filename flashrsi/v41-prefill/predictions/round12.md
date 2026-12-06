# v41-prefill round 12 -- prediction (written before measuring, 2026-12-06 06:35Z)

## Cause (from round 11)
With DS4_MXFP4_MM_ID=1 the chunked prefill of DeepSeek-V4-Flash-MXFP4 runs but
its greedy output is wrong from the first token, while the MXFP4 mm_id kernel
matches the CPU dequant oracle (rel L2 3.4e-4). Some other stage of the chunked
path is wrong for this model.

## Action (diagnostic first)
Run the existing per-layer splitter (src/bin/chunk_attn_split.rs ->
DecodeRunner::attn_split_probe) on the MXFP4 model with DS4_SSD_STREAM=1
DS4_MXFP4_MM_ID=1, short prompt (DS4_ASPLIT_SECTIONS=2, ~120 tokens, inside
raw_cap): per layer, chunk-vs-per-token cosine of the layer input residual
and of the attention output at target_pos. Then fix the stage it names and
re-run the round-11 end-to-end greedy comparison.

## Prediction
- the divergence is already visible at ~120 tokens (not a long-context bug);
- it originates in an FFN, not in attention (attention kernels are shared
  with the Q2/IQ2 models whose chunked path is coherent; the FFN glue around
  the new MXFP4 chain -- routed weights/scale, the half mid, the stream pool
  binding -- is the new part);
- KPI magnitude for the round, if the fix lands and greedy matches: "+250"
  ms/token saved off 556 (the round-11 2x on the wall: 320.8 s for prefill +
  32 decode vs 634.6 s).
- falsifiers: no divergence at 120 tokens (then it is length-dependent);
  first divergence in attention; the fixed path still mismatches.


## Observed (2026-12-06 06:35-09:00Z)

Localisation (src/bin/chunk_attn_split, 135-token prompt, MXFP4, stream):
- chunk vs per-token layer-input cos: L1 0.8915 falling to ~0.45 by L42 --
  origin L0's FFN (attention/KV matched).
- DS4_HASH_MM_ID=0 (hash layers via the K=1 blit): L0-L2 exact, drift resumes at
  the first mm_id layer. DS4_MOE_MID_CLAMP=1e30: no change (clamp excluded).
- DS4_POOL_VERIFY (new diagnostic, macos.rs chunk_pool_bind): the stream chunk
  pool is byte-identical to the GGUF for every expert, LRU- and SSD-sourced.
- in situ, the mm_id routed output of L0 matches the CPU dequant oracle
  (cos 1.000000 on rows 0/99/198) while the blit routed output was exactly 0.
- DS4_BATCH_SKIP_MOE=1 (zero every routed MoE on the chunk side): chunk then
  matches the per-token "reference" at cos 0.996-0.999 on all 43 layers.

Root cause: the PER-TOKEN path was wrong. moe_routed_step_encode bound the
tile-rs-emitted MXFP4 pair/sum6 kernels with antirez's ABI (args struct at
buffer 0, weights from buffer 2, NSG 4) while they take pointers at 0..7, each
scalar as its own constant, NSG = NR0 = 2. Every MXFP4 per-token routed MoE
wrote nowhere: moe_routed_step returned all zeros (|pt| 0 vs oracle 13.6-24.0,
tests/mxfp4_mm_id_oracle.rs). Its fluent-looking text was a copy of the prompt.

Fix: an MXFP4 branch in moe_routed_step_encode binding the emitted ABI. Test now
asserts per-token == oracle (cos 1.000000, |pt| == |oracle|, layers 0 and 5).
After the fix: hash layers exact, non-hash layers cos 0.97-0.99 (half-precision
GEMM + router flips; the zeroed-routed control was 0.996-0.999).

End to end, 1019-token prompt (ends "...accepting that the ic"), greedy 32:
| path | text | request |
|---|---|---|
| chunked (DS4_MXFP4_MM_ID=1) | "sheets themselves had moved across the whole landscape, grinding and carrying as they went.\n\nOrchestral tuning drifts upward ..." | 414.5 s |
| per-token (fixed) | "Here is a continuation of the text, maintaining the same observational, factual, and slightly poetic style.\n\n...e sheets themselves had moved ..." | 1779.6 s |

Both are now coherent; the chunked path reproduces the source text verbatim.
The first greedy token still differs, so the round's strict gate (tokens match
the per-token path) is NOT met. The per-token request went 634.6 -> 1779.6 s
(live experts; not yet decomposed into compute vs page-cache state).
Verdict: inconclusive on the KPI (not read); correctness bug fixed in the
per-token path. Next: arbitrate the first token against an external reference
(llama.cpp on the same GGUF), then flip DS4_MXFP4_MM_ID default-on and read the KPI.
