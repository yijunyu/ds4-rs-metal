# Round 78 — test the binding MECHANISM instead of waiting for weather

The open question is why `--membind=0,1` is 1.44x faster than `--interleave=all` on a quiet host yet
loses ~37% when the host is busy, while interleave moves only 2.8% across loads 56–110. The
confirming measurement needs a host busy of its own accord, and **making it busy to measure it is
not something to do to other tenants**. So test the *mechanism* at low load instead.

The hypothesis on record (plausible, untested): membind to 2 of 8 nodes contends for **those two
nodes'** bandwidth with every other tenant, while spreading across all 8 does not.

## The experiment, one variable

The two configurations compared so far differ in **both** thread placement and memory placement, so
neither result isolates either. Fix the threads and vary only the memory:

| arm | cpunodebind | membind | nodes of memory |
|---|---|---|---|
| **B** (measured) | 0,1 | 0,1 | 2 |
| **B4** (new) | 0,1 | 0,1,2,3 | 4 |
| **B8** (new) | 0,1 | all | 8 |
| **A** (measured) | — (all) | interleave all | 8 |

`-t 32` keeps CPU count non-binding in every arm (80 CPUs on nodes 0,1 alone). Three standalone
invocations each, load read before each, spread across invocations as the error bar — the design
rounds 74 and 77 established as the only sound one here.

## Prediction

**Widening the memory while holding threads on 2 nodes costs speed at low load: B4 at 6.6–7.3 and
B8 at 5.8–6.8, both below B's 7.74 and above A's 5.36.** Point estimates **6.9** and **6.2**,
confidence **0.55**.

| outcome | reading |
|---|---|
| **F1 B > B4 > B8 > A** | a clean locality gradient. The speed comes from memory locality, and A's deficit is *mostly* memory spread rather than thread spread. The robustness hypothesis gains plausibility without being proven |
| **F2 B4 ≈ B ≫ B8** | two nodes and four are equivalent, so **B4 may be fast AND more robust** — a better recommendation than either measured arm, and worth confirming in a busy window |
| **F3 B8 ≈ A** | thread placement contributes nothing and the whole A-vs-B difference is memory placement. Clean, and it makes `--interleave=all` simply the slow memory policy |
| **F4 B8 ≫ A** | thread placement matters a lot on its own, and the interleave result is not mainly about memory. The recorded hypothesis would then be addressing the wrong half of the difference |

**F2 is the outcome worth wanting and F4 the one that would embarrass the hypothesis.** Note this
round cannot establish robustness at all — it is a low-load mechanism probe, and saying otherwise
would be the same overreach the record has already punished three times.
