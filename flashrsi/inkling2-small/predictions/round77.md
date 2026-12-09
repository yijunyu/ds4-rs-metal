# Round 77 — make the binding comparison equal, because I made it unequal

Round 76 withdrew my own claim that binding B beats `--interleave=all` at 7.74 vs 3.73: the first
figure is standalone, the second came from position 2 of a three-cell sweep, and a multi-cell
invocation under-reports by **20–31%**. So **binding A at t=32 has never been measured standalone,
and at t=32 it has never been measured at all** — A's only sweep was t=8/16/24.

Three standalone invocations of `--interleave=all` at t=32, same as round 74's design for B.

## What the record already says, read carefully

At t=24 the two sweeps give A=3.34 and B=4.87, **ratio 1.46**. That pair is roughly position-matched
— A's t=24 was last of three and B's was last of two — so the binding effect there is probably real
rather than an ordering artefact. That is the basis for the prediction, and it is a weaker basis
than it looks, since "roughly matched" is doing real work in that sentence.

## Prediction

**A standalone at t=32 lands at 5.3 tok/s, band [4.5, 6.5], confidence 0.6.**

| outcome | reading |
|---|---|
| **F1 4.5–6.5, below B** | the direction survives and the margin is finally established on equal instruments, at roughly 1.2–1.7x |
| **F2 7.6 or above** | **the binding makes no real difference and my whole A-vs-B story was the position artefact.** My round-72 and round-76 statements about binding would both be wrong, not just imprecise |
| **F3 above B's 7.9** | `--interleave=all` actually *wins* and every binding claim in this record inverts, including the one carried into HOLD.md and the memory file |
| **F4 below 4.5** | the gap is wider than the sweeps suggested; the sweeps were flattering A |

**F2 is the branch with teeth.** It is live precisely because I have now twice stated a binding
conclusion from instruments I had not matched, and the second time I caught it only after writing it
into a durable file. If F2 fires, the KPI figure of 7.74 still stands — it was measured, whatever
the reason it is high — but the *explanation* attached to it in three places is wrong and all three
need correcting.

## Protocol

`numactl --interleave=all llama-bench -m <shard1> -p 0 -n 128 -t 32 -r 5 -lm auto`, **three separate
invocations**, load printed before each. Identical to round 74 in every respect except the numactl
argument, which is the point: one variable, matched instruments, and the spread across invocations
as the error bar.
