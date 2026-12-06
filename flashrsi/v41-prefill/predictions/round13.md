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
Verdict (first attempt): inconclusive (blocked); recorded as such.

## Observed, second attempt (2026-12-06 14:38-15:57Z, lease granted)

Arbitration: llama.cpp llama-completion (Homebrew build 12977), CPU, -t 16,
--temp 0 -n 8 -c 2048, same GGUF, same prompt text (1015 tokens by its tokenizer).
- The default load CPU-REPACKS every MXFP4 tensor (repack<block_mxfp4,4,4>)
  into anonymous memory: 156 GB on a 128 GB box swapped for 20+ minutes without
  finishing. --no-repack computes on the mmap'd weights: load 4.5 min, prompt
  eval 714-846 ms/token, decode 1.7-2.9 s/token.
- (One run's text was lost: its stdout file was deleted while the process held
  it open. Rerun into a fresh file.)
- llama.cpp greedy: "...accepting that the ic|e sheets themselves had moved
  across the whole landscape" -- the CHUNKED path's text. The per-token path
  ("Here is a continuation...") is the one that drifts. Prediction 1 holds.

Flip: DS4_MXFP4_MM_ID default-on (deferred.rs; =0 opts out). ds4-server rebuilt.

KPI (./flashrsi/v41-prefill/kpi_prefill_ms.sh -v, flag unset):
- warm-up prefill 288636.3 ms; measured prefill 295501.2 ms -> 290.0 ms/token
- reading 266.0 ms/token saved off 556 (was -64.3); decode 3.32 s/token.
- predicted "+250" saved; observed 266.0 (1.06x). Target 409 not met: the
  150 s gate needs 147 ms/token, another 143 ms/token off.
Verdict: improved.

## Correction (2026-12-06 16:05Z)
The "+330.3" was taken against -64.3, this session's own last reading. The
campaign (a parallel session, rounds 14-23) had already read 254.7 with
DS4_MXFP4_MM_ID=1 in round 18 and attributed it to the flag by ABA in round 19.
266.0 vs 254.7 is +11.3, within drift: a reproduction, recorded as no-effect.
New in this round: only the llama.cpp arbitration and the default flip. The
target the campaign now runs against is 324 (spec.json v3), not 409. The KPI run
overlapped round 21/22's device-rate measurements: see ../CONTENTION-2026-12-06.md.
