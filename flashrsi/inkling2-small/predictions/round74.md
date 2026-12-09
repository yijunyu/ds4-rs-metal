# Round 74 — give the number a real error bar

Round 73 established that **llama-bench's plus-or-minus is not the uncertainty on the figure**: the
same cell read **7.05 ± 0.04** and then **6.08 ± 0.31**, a 14% gap between invocations against under
7% within one. So the KPI currently has no honest error bar, and the four low-load cells straddle
the target (6.08, 6.47, 7.05, 7.52 against 6.49).

The fix is the obvious one and it does not need anybody to move: **three independent invocations of
the best cell**, each a fresh process that re-maps the model, with load read before each. The
spread across them IS the error bar.

## Prediction

**Mean 6.8 tok/s, between-invocation spread 10–18%, and the target met in the mean.**

Point estimate **6.8**, band **[6.2, 7.4]** for the mean, confidence **0.7**.

| outcome | reading |
|---|---|
| **F1 mean 6.5–7.5, spread 10–18%** | round 73's verdict stands with a real error bar, and the target is met with a margin smaller than the scatter |
| **F2 mean below 6.49** | **the target is MISSED in the mean** and round 73 was carried by its two luckiest invocations. The answer would then be "at the target, not above it" |
| **F3 spread under 5%** | the 14% gap in round 73 was not invocation noise but something that changed between those two runs — load, cache state, or a tenant — and it needs naming before any figure is quoted |
| **F4 mean above 7.5** | the figure is better than round 73 found; check whether load fell further rather than crediting the model |

**F2 is the branch to watch.** Round 73 flipped the campaign's answer on a single invocation and I
confirmed it with one that came in 14% lower; two of the four low-load cells do not clear the
target. A mean below 6.49 is entirely live.

## Protocol

`numactl --cpunodebind=0,1 --membind=0,1 llama-bench -m <shard1> -p 0 -n 128 -t 32 -r 5 -lm auto`,
**three separate invocations**, load printed before each and after the last. Nothing else changed
from round 73's winning cell. My own benchmarks are themselves part of the load, so each
invocation's load reading is reported beside its rate and the rates are **not** averaged without
showing the loads they were taken at.
