# Round 25 - one command buffer per token-layer for the experts

Written 2026-12-12, before the measurement. Round 24 split the 350-token
prefill's 1,003.1 s into 476.3 s of command-buffer wait over 845,656 commits
(0.56 ms each) and 526.8 s of CPU-side per-commit work (0.62 ms each). The
commit count is the lever: the MoE loop commits three times per expert per
token - 24 commits per token-layer - because each `run` creates a command
buffer, commits it and waits.

## The round

Encode every selected expert's gu -> situ -> down dispatches into **one command
buffer per token-layer** (the encoder keeps them ordered; the buffers are
per-expert so nothing is overwritten), commit once, wait once, then read the
eight result buffers and accumulate. No kernel changes, no arithmetic changes:
the same dispatches, one commit instead of 24.

## Predictions, with the witness that decides each

P1. **The commit count falls by the MoE's share.** 8 experts x 3 commits = 24
commits per token-layer become 1; over 350 x 48 token-layers the count falls
from 845,656 to ~459k. Witness: the dispatch line's count.

P2. **The wait component falls with it.** The MoE is 24 of the ~50 commits per
token-layer; collapsing them should remove ~23 x 16,800 x 0.56 ms = 216 s of
wait. Predicted wait 260-300 s and prefill 750-850 s (the drive state moves
the wall by +-3%, so the wait seconds are the stable witness).

P3. **The 8-token frame is unchanged.** Same tokens, same prefill distribution.

P4. **The KPI stays 0.000.** No protocol run, and the window guard still
refuses 1135 > 1024.

## Falsifiers

- F1: the commit count does not fall to ~459k - the batching is not taking.
- F2: the wait does not fall by at least 100 s - the per-commit cost is not
  where round 24 measured it.
- F3: the 8-token completion changes - the encoder batching broke ordering or
  buffer lifetime, and the round stops at that defect.

## What this round does not claim

Not the attention half's commits, not a GPU-resident layer (the reads that
force the remaining commits are untouched), and not the KPI. It tests whether
the MoE's commit count - measured, not guessed - is worth collapsing first.
