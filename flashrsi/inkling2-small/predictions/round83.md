# Round 83 — locate the crossover, and check whether the sliding window shapes the curve

Round 82: **7.93 ± 0.02 at depth 0**, **5.98 ± 0.06 at depth 4096**, target 6.49 missed at the
latter. The crossover lies between, and that number is the practically useful one: **how long a
conversation can run before the target is lost.**

## The shape the declared structure predicts

`sliding_window = 1024` with an iswa cache. Attention cost per generated token at depth *d*:
windowed layers pay `min(d, 1024)`, global layers pay `d`. So the **slope is steeper below 1024**
(every layer growing) and **shallower above** (only the global layers). The curve should bend down
fast to 1024 and then decline more gently — which puts the crossover *later* than a straight line
between the two measured points would.

Straight-line interpolation from 7.93 to 5.98 would give 7.44 at d=1024 and 6.96 at d=2048, crossing
6.49 near d≈3000. The SWA shape predicts **below** that at 1024 and **flatter** after.

## Prediction

**d=1024 → 7.0, band [6.6, 7.4]. d=2048 → 6.5, band [6.1, 6.9]. Crossover d ≈ 2000–2600.**
Confidence **0.45** — low, and for the same reason round 82's was: I still have not measured this
model's global-to-local layer ratio, which is the one number the whole shape argument needs.

| outcome | reading |
|---|---|
| **F1 steep to 1024 then flattening, crossover 1500–3000** | the declared window is shaping the curve, and the crossover is a usable figure for "how long a conversation may be" |
| **F2 straight line from 0 to 4096** | the window is **not** shaping the curve. Either the global layers dominate the cost, or the window is not doing what the metadata says — worth a `-d 16384` point to tell those apart |
| **F3 crossover below 1024** | the target is lost almost immediately and the depth-0 figure is close to meaningless for any real use |
| **F4 d=2048 still above 6.49 while d=1024 ≈ 7.9** | the drop is concentrated *between* 2048 and 4096 — the opposite shape, and attention growth would not explain it. Would point at something crossing a capacity boundary instead |

**F3 has teeth for the practical answer; F4 would mean the mechanism is not attention at all.**

## Protocol

Each depth its own standalone invocation, `-d 1024` and `-d 2048` alternating, three each —
because a multi-cell sweep under-reports 20–31% with position correlating perfectly with depth, which
would manufacture exactly the curve being looked for. `numactl --cpunodebind=0,1 --membind=all`,
`-p 0 -n 128 -t 32 -r 5 -lm auto`, load read before each.
