# Round 38 prediction (written 2026-12-06 21:50Z, BEFORE measurement)

Policy: claude-opus-5.5.

## Cause
Round 34 measured DS4_V41_BATCH_ATTN_OUT=1 (O_proj read once for all four slots
instead of four times) at +12.9% (A1 5.201 -> B1 5.874), but under the drifted
protocol (EXPERT_CACHE=96, no PIN_EXPERTS). Round 37 showed the correct D
protocol (EXPERT_CACHE=0) reads 8.46 at HEAD. The lever has never been read
under the protocol the 8.908 best was taken on.

## Action
HEAD only, one binary. Env = round 37's pinned round-24 environment
(D with EXPERT_CACHE=0 + PIN_EXPERTS SERVE_BATCH BATCH_PROJ BATCH_CHAIN
BATCH_CHAIN_PROJ CHAIN_B_SHEXP_N PREFIX_CACHE PREFIX_DISK COST).
  A = that env; B = A + DS4_V41_BATCH_ATTN_OUT=1.
Prewarm, then A, B, B, A with bench/v41_slots.py --slots 4 --json --dry-run --warmup.
Host gate: 1-minute load average logged before every arm; an arm started above
load 6 or with another GPU/CPU-heavy tenant is void, not averaged.

## Prediction
- B over A by +6..+13% on the clean pairs (smaller than round 34's +12.9%:
  under BATCH_CHAIN_PROJ chain_a already carries the batched project, and round
  24 cut attn_out_chain wall 132 -> 35 ms, so less O_proj overhead is left).
- B reads 9.0-9.6 C4: a new best over 8.908 if the A arms reproduce ~8.5.
- byte-identical b3d28506bea89b19 on every arm, else the arm is rejected.
- falsifiers: B - A < +3% (the lever is subsumed by BATCH_CHAIN_PROJ under D);
  B faults or loses byte identity (the reorder conflicts with CHAIN_PROJ);
  A arms below 7.5 on a quiet host (round 37's 8.46 was itself a high).

## Observed (2026-12-06 23:02-23:21Z, lease held, watcher-gated start)
Binary: target/release/ds4-server was rebuilt by the parallel v41-prefill session at
23:03:43 (sha 67ec200e -> 9f37a718, HEAD f77af9b family), BEFORE arm 1 (23:06:50);
the sha stayed 9f37a718 through all four arms, so every arm ran one binary.
| arm | flags | C4 | batch wall | load1 at start |
|---|---|---|---|---|
| 1 | A | 8.598 | 62.9 s | 3.32 |
| 2 | B (+BATCH_ATTN_OUT) | 8.561 | 63.4 s | 4.67 |
| 3 | B | 3.447 | 151.5 s | 4.51 |
| 4 | A | 2.860 | 181.8 s | 4.80 |
All four arms byte-identical, b3d28506bea89b19.

Arms 3-4 collapsed together with low CPU load: iostat at 23:21 shows ~543 MB/s
reads on the external disk while no ds4-server of mine was running -- a parallel
reader of the USB volume (v41-prefill's round 39/40 streams its 156 GB GGUF from
the same T7) evicting/contending the Coder pages. They are void for the comparison.

Reading on the clean pair: B - A = -0.4% (8.561 vs 8.598). The first falsifier
fires (B - A < +3%): under the correct D protocol, with BATCH_CHAIN_PROJ already
batching the chain-A projections, BATCH_ATTN_OUT adds nothing. Round 34's +12.9%
was a property of the drifted protocol (EXPERT_CACHE=96), not of the lever.
A at 8.598 reproduces round 37's 8.46 (+1.6%), so the D baseline is ~8.5-8.6,
within 4% of the 8.908 best.

Verdict: no-effect. Caveat: one clean pair only (the second pair was destroyed by
I/O contention), so the null is single-setting.
Next: the quiet-host gate must also check external-disk reads (iostat on the T7),
not only CPU and ds4-server; then pick a lever that cuts the per-step wall left after
CHAIN_PROJ (re-profile with DS4_V41_COST=1 under D to find it).
