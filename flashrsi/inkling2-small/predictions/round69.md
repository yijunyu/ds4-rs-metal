# Round 69 prediction — re-measure under interleave, and redo the discrimination that the artefact spoiled

## Why this round

Round 68 showed the two-node pinning cost 2.73x, so every rate from rounds 61-67 describes a
quarter of this machine. Three things must be redone before any estimate is restated:

1. the 8B's best rate, with enough repetitions to quote (the interleaved spreads were 20-30%);
2. the **thread sweep**, because the old 16-24 peak was found under a constraint that no longer
   applies and the 4B was still gaining at 24;
3. the **byte-versus-layer discrimination**, which round 67 ran inside the artefact.

## A design as a 2x2, so the comparison cannot be unequal again

Both models, both bindings, same thread counts, same invocation set, back to back. The error of
rounds 61-68 was comparing numbers taken under different conditions; a factorial removes that by
construction.

| | interleave=all | cpu+membind 0,1 |
|---|---|---|
| Qwen3-8B IQ4_XS, 4.58 GB, 36 layers | cell A | cell B |
| Qwen3-4B IQ4_XS, 2.27 GB, 36 layers | cell C | cell D |

## P1 — the 8B's peak under interleave, and where it sits in thread count

**Prediction: peak 14-22 tok/s, at 64-160 threads.** Basis: 14.70 was already measured at 24
threads with all nodes' memory available, and the constraint that made 32+ threads harmful was
two-node memory bandwidth, which is gone. The machine has 320 cores and 8 nodes.

- **F1a** peak in 14-22 at 64-160 threads -> the pinning was the whole story and the host's real
  decode rate is several times what rounds 63-66 recorded.
- **F1b** peak still at or below 32 threads -> there IS a thread wall independent of the memory
  binding, and part of the synchronisation story survives.
- **F1c** peak above 22 -> larger than the interleaved point already measured; check the load
  average, because the host's tenancy has moved twofold today.

## P2 — the discrimination, now under correct conditions

Rate ratio of the 4B to the 8B, same binding, same threads. Bytes differ 2.02x; layers are equal
at 36, verified from each model's own metadata.

- **byte-limited** -> ratio about **2.0**
- **layer-limited** -> ratio about **1.0**
- under the artefact the ratio was **7.47**, which is what flagged the artefact in the first place

**Prediction: ratio 1.8-2.6 under interleave.** If it lands near 2.0 the byte reading wins and the
implied Small rate is `8B_rate x 4.5813 / 3.8486`. If it lands near 1.0 the layer reading wins and
the implied rate is `8B_rate x 36 / 48`.

| 8B peak | byte reading -> Small | layer reading -> Small | vs target 6.49 |
|---|---|---|---|
| 14.7 | 17.5 | 11.0 | both over |
| 18 | 21.4 | 13.5 | both over |
| 22 | 26.2 | 16.5 | both over |

**The target is met on every combination in this table**, so P2 no longer decides pass or fail,
only the margin. It is still worth measuring, because the margin is what the eventual resident
run will be checked against, and because round 67's ratio of 7.47 is unexplained and an
unexplained factor of 3.7 sitting in the record is a liability.

## P3 — why the 4B was fast under the binding when the 8B was not

Round 67's 7.47x ratio has no account yet. One possibility: the 4B had just been downloaded, so
its pages were recently placed, while the 8B's pages were hours old with ~100 GB of transfer
written since, and may have been evicted and re-read or scattered. **Prediction: cell D will come
out well BELOW round 67's 40.57**, because the 4B's pages are no longer freshly placed.

- **F3a** cell D is much below 40.57 -> the 4B's advantage was page-placement history, not the
  model, and round 67's ratio was an accident of timing
- **F3b** cell D reproduces about 40.57 -> something about the 4B genuinely tolerates the binding,
  and the 3.7x remains unexplained and must stay flagged

This cannot be tested by dropping caches, since that needs root on a shared host and this session
does not have it and would not take it.

## Instrument discipline

- five repetitions per point, not three, because the spreads that prompted this round were a fifth
  to a third of their means;
- the load average is read immediately before and after the whole set, and any claim is qualified
  by how much it moved;
- all four cells in one run so no cell is taken under different tenancy than another;
- per-model metadata layer counts already verified: 36 for both.
