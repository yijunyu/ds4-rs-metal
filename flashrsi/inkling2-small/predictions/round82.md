# Round 82 — does the rate hold at a realistic context depth?

Every figure in this campaign, all 21 of them, was measured with `-p 0 -n 128`, which llama-bench
turns into **`n_ctx = 256`** — read from the load log. That is **near-zero depth**. A single-stream
decode a person would actually run carries thousands of tokens of KV, and attention over a long
cache costs more per token.

So "Inkling-2-Small decodes ~8 tok/s" may be true only of an empty context. **That is the most
decision-relevant gap left**, and it is the kind of claim that would embarrass this record if
someone quoted it and then ran a real conversation.

## Structure worth predicting against

The model declares **`sliding_window = 1024`** and the loader builds an **iswa** KV cache — a
non-SWA cache *and* an SWA cache. So the SWA layers' attention cost should **plateau past 1024
tokens** while the non-SWA (global) layers keep growing linearly. The depth cost should therefore be
real but bounded, not catastrophic.

## Protocol — and the artefact this round must dodge

**Each depth must be its own standalone invocation.** A multi-cell sweep like `-d 0,512,2048,8192`
would be exactly the instrument round 76 measured as **under-reporting by 20–31% with a 16.7%
position gradient** — and here position would correlate perfectly with depth, manufacturing a depth
effect out of nothing.

So: **alternate `-d 0` and `-d 4096`, three invocations each, counterbalanced in time**, at
`numactl --cpunodebind=0,1 --membind=all ... -t 32 -r 5`. Load read before each.

## Prediction

**`-d 4096` costs 10–20%: 6.5–7.3 tok/s, point estimate 6.8, and the target still clears.**
Confidence **0.5** — low, because I have no measurement of this model's global-to-local layer ratio
and the whole prediction rests on the SWA plateau doing most of the work.

| outcome | reading |
|---|---|
| **F1 6.5–7.8 (−5 to −20%)** | depth cost modest, SWA doing its job, the KPI holds above target at realistic depth and the headline needs only a depth annotation |
| **F2 below 6.49** | **the target is MISSED at realistic depth.** The honest headline becomes "clears 6.49 only at near-zero context", and every figure in this record needs a depth qualifier. This would be the most consequential correction of the campaign |
| **F3 ≈ 8.0, no cost** | SWA caps essentially everything and depth is free — surprising, and I would want `-d 16384` before believing it |
| **F4 below 4.0** | severe depth collapse; the rate axis would need re-opening at realistic depths rather than being declared converged |

**F2 is the branch with teeth and it is live.** Declaring the rate axis converged while every
measurement sat at `n_ctx=256` was an omission, not a conclusion, and I am naming it as mine.
