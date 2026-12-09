# Round 79 — sweep thread confinement, and clean up a confound round 78 left in its own conclusion

## First, a confound in round 78 that I am naming before using its conclusion

Round 78 concluded that **thread placement** is worth 1.49x, by comparing
`--cpunodebind=0,1 --membind=all` (8.01) against `--interleave=all` (5.36) and arguing memory was
wide in both. **That argument is not clean.** `--interleave=all` forces **round-robin page
placement**; `--membind=all` merely *permits* all nodes while allocation stays first-touch local.
So those two arms differ in thread placement **and** in page policy — the very defect round 78
criticised in the arms before it.

This round's unconfined arm uses `--membind=all` with no `cpunodebind`, which holds page policy
fixed and leaves thread placement as the only variable.

## The sweep, memory held wide at `--membind=all` throughout

| arm | cpunodebind | CPUs available | t=32 occupancy |
|---|---|---|---|
| N1 | 0 | 40 | 80% |
| N2 (measured, 8.01 ± 0.06) | 0,1 | 80 | 40% |
| N4 | 0,1,2,3 | 160 | 20% |
| N8 | none | 320 | 10% |

Three standalone invocations per new arm, load read before each.

## Prediction

**Monotone decreasing in thread spread, with N1 possibly penalised by CPU crowding:**
N1 **8.0** [7.5, 8.3], N4 **7.0** [6.5, 7.5], N8 **5.6** [5.2, 6.0]. Confidence **0.5**.

| outcome | reading |
|---|---|
| **F1 N1 ≈ N2 > N4 > N8** | thread locality is the lever and the gradient quantifies it. Round 78's conclusion survives its confound |
| **F2 N1 > 8.3** | tighter is better still and the optimum is a single node — a new best configuration |
| **F3 N1 < N2** | 40 CPUs for 32 threads is too tight; the lever is locality *subject to* CPU headroom, optimum at 2 nodes |
| **F4 N8 ≈ 8.0** | **thread placement is NOT the lever.** Round 78's 1.49x would then belong to `--interleave=all`'s forced page round-robin, and round 78's attribution is wrong — caught by the control it failed to run |

**F4 is the branch with teeth and it is live**, because round 78 compared two arms that differed in
two things and I only noticed afterwards. If F4 fires, the practical recommendation barely moves —
the best configuration stays what it is measured to be — but the *explanation* in `sim.json`,
`HOLD.md` and the memory file is wrong in three places and all three need correcting.
