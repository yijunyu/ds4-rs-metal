# Round 81 — the discriminator for "one node is too tight", plus a direct look at who is on node 0

Round 80's reading: at loads around 50–57, **two** nodes held tight (8.07/8.00/7.95) while **one**
node scattered (6.98/6.78/8.03, with within-invocation sd of 1.96 in two of three). The story: one
node is 40 CPUs for 32 threads — **80% occupancy** — so a single other tenant landing on node 0
contends directly, while two nodes sit at 40% and have headroom.

That is a hypothesis from two arms measured in different rounds. The discriminator is to run them
**against each other, counterbalanced, at the same load**: N1, N2, N1, N2, N1, N2.

## And a diagnostic that costs nothing

The story makes a checkable claim about the *world*, not just about the rates: **node 0 should have
runnable tasks on it that are not mine.** `ps -Ao psr=` gives each process's current CPU, and node 0
is CPUs 0–39. So count runnable tasks per node before each invocation. If node 0 is empty of other
tenants whenever N1 is slow, the occupancy story is wrong regardless of what the rates do.

This is the kind of check the record keeps finding missing: a mechanism that predicts something
*other than the measurement it was invented to explain*.

## Prediction

**N2 at 7.9–8.1 and tight; N1 at 6.8–8.0 with at least one invocation showing within-sd above 1.0.**
Point estimates **8.0** and **7.4**. Confidence **0.55**.

| outcome | reading |
|---|---|
| **F1 N2 tight ≈8.0, N1 scattered** | the occupancy story is supported and `--cpunodebind=0,1` is the recommendation on design rather than on contrast |
| **F2 both tight and equal** | round 80's N1 scatter was that hour's tenancy on node 0, not a property of one-node confinement. No recommendation difference, and round 80's contrast was a coincidence of scheduling |
| **F3 N1 tighter or higher than N2** | the story is backwards and I should stop telling it |
| **F4 both scattered** | tightness is not about node count at all; the within-invocation swings have another cause and both round 79's 0.1% and round 78's 0.7% were quiet-hour luck |

**F4 would be the most deflating and it is live**, because the only two very tight results in this
campaign (0.1% and 0.7%) both came from windows when the host was quietest. If F4 fires, the floor
across conditions — 6.78 to 8.07, all above target — is all this campaign ever actually established
about the rate, and every tight figure in it was weather.
