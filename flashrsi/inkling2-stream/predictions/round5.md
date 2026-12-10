# Round 5 — the expert stream, priced

Written 2026-12-10, before the trace is run.
The round measures the one input M3's 0.1-1.0 tok/s band is missing: how often the 8-of-384 router
re-selects an expert that a per-layer LRU cache already holds. It adds no served path and no kernel.

## What was read before predicting

- The router is the one round 3 matched to llama.cpp: `sigmoid(ffn_gate_inp)` plus the
  `exp_probs_b` selection bias, top-8 of 384, weights renormalised and scaled by 8.
- The expert bytes: `ffn_gate_up_exps` is `[4608, 2*2304, 384]` and `ffn_down_exps` is
  `[2304, 4608, 384]`; the 40 sliding-window layers carry IQ2_XXS and the 8 global layers carry
  IQ2_S for the fused gate/up tensor. Eight experts over 48 layers is roughly 3.3 GB per token at
  zero hits; the probe prints the exact total.
- The v41 cache prior: a 96-slot per-layer cache on DeepSeek's 8-of-256 router measured 79.2% at
  token 1 and 91.7% at token 128. 96 slots cover 37.5% of 256; on Inkling's 384 the same slots
  cover 25%, so the same hit rate is not expected, but the router is unlikely to be uniform.
- The round-4 session decodes one token in 5.24-5.41 s and reads 5.84 GB; the trace is 5 prefill
  steps plus 64 greedy decodes, i.e. 69 positions x 48 layers x 8 ids.

## The prediction

| field | value |
|---|---|
| metric | single-stream served decode tok/s, Inkling-2-Small on the ds4 engine |
| direction | flat |
| value | **0.000**, unchanged |
| basis | the trace is a CPU measurement of the router; no served path is added, so the reader still reads the load refusal |

The round's **witnesses**, stated as predictions too:

- **W1** the trace has **69 positions x 48 layers x 8 ids**, every id **< 384**, and each row has
  exactly eight selections;
- **W2** the 96-slot per-layer LRU hit rate over the trace is **>= 50%** (predicted 50-90%, point
  estimate ~70%);
- **W3** the 32-slot hit rate is **>= 25%**, i.e. the curve has a usable knee below 96 slots;
- **W4** the frozen KPI reader still returns `0.000` with exit 0.

The implied read at the point estimate is `0.3 x ~3.3 GB = ~1.0 GB` of expert bytes per token, down
from ~3.3 GB at zero hits. That is the number M3's band needs.

## Falsifiers

- **F1** the trace is missing, short, or has a layer/selection count other than 69 x 48 x 8;
- **F2** an expert id is `>= 384` → the router/top-k is wrong;
- **F3** the 96-slot hit rate is below 50% → the cache is weaker than the M3 band assumes; the round
  then reports the measured curve rather than the prediction;
- **F4** the 32-slot hit rate is below 25% → the routing is diffuse and a small cache cannot help;
- **F5** the reader exits 3, or reports a rate above 0.

## What this round is not

It is not the served path and it does not move the KPI. It prices the cache that M3 depends on; if
the hit rate is low, M3's band must be re-derived before the served work starts.
