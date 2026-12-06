# v41-prefill round 13 -- prediction (written before measuring, 2026-12-06 09:15Z)

## Cause (from round 12)
With the per-token MXFP4 routed MoE fixed, the chunked prefill (DS4_MXFP4_MM_ID=1)
and the per-token path are both coherent on the 1019-token prompt but disagree
on the first greedy token ("sheets" vs "Here"). Residual drift between them is
cos 0.97-0.99 per layer. Neither is a trustworthy reference for the other.

## Action
Arbitrate with an independent engine: llama.cpp (Homebrew build 12977, has
llama_model_deepseek4) on the same GGUF and the same prompt text, greedy,
first 8 tokens. Whichever of our paths matches its first token is taken as
correct. If the chunked path matches, flip DS4_MXFP4_MM_ID default-on and read
the KPI with ./flashrsi/v41-prefill/kpi_prefill_ms.sh.

## Prediction
- llama.cpp continues the source text, like the chunked path ("sheets
  themselves had moved ..."): the prompt ends mid-word ("the ic") inside prose
  that the model has just read once, and a raw completion should copy it; the
  per-token "Here is a continuation" is an assistant-style reply.
- KPI if the flip lands: "+250" ms/token saved off 556 (prefill ~ 300 ms/token,
  from round 12's 414.5 s for prefill + 32 decode).
- falsifiers: llama.cpp starts with the per-token text (then the chunked path
  has a real defect); llama.cpp cannot load the model on this box (then the
  round is inconclusive and the arbiter must change); KPI read > 400 ms/token.


## Observed (2026-12-06 09:23-09:33Z)

No measurement. `crsi device acquire` refused the lease: omp's standing
Qwen4-35B-A3B llama-server service (port 8022) holds 25 GB on ultrahub. The
arbitration script was started anyway (it did not gate on the lease result),
sat in llama.cpp model load for ~9 minutes and was stopped before producing a
token. Nothing was read; the prediction is unchecked.
Verdict: inconclusive (blocked). Next: rerun the llama.cpp arbitration once the
lease is granted, with the script gated on the acquire exit code.
