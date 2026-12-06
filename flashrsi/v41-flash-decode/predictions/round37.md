# Round 37 prediction (written 2026-12-06 17:30Z, BEFORE measurement)

Policy: claude-opus-5.5. Waiting on the device (ultrahub leased to v41-prefill).

## The question this round settles
Best C4 is 8.908 (round 24, commit 705934e, BATCH_CHAIN_PROJ + CHAIN_B_SHEXP_N).
Round 30 then read 6.66 for its control "on a clean machine, prewarm on", and
recorded the cause as unknown. Rounds 35-36 attributed the gap to page-cache
warmth, but round 34's B1 arm ran with ZERO stalls and still read 5.874, so
warmth was never shown to be the gap.

Between 705934e and round 30 (7d2928a) only two commits touch crates/bench:
b34b787 (msl codegen framework, new files + v41_bridge/v41_step edits) and
7d2928a itself (MERGE_MOE_CB). Since then much more has landed (v41-prefill's
MXFP4 path, deferred.rs/macos.rs edits). So the gap is either code or
environment, and one paired replay separates them.

## Action
Same quiet window, same flags (round 24's: DS4_V41_BATCH_PROJ=1,
DS4_V41_BATCH_CHAIN=1, DS4_V41_BATCH_CHAIN_PROJ=1, DS4_V41_CHAIN_B_SHEXP_N=1;
verify against the row-229 bench note before running), same prewarm:
  arm OLD = a worktree at 705934e, built release
  arm NEW = HEAD, built release
run OLD, NEW, NEW, OLD (ABBA) with bench/v41_slots.py --slots 4 --json after
bench/v41_prewarm.py, and no other tenant above 2 GB (re-prewarm after any
v41-prefill run: its 156 GB T7 stream evicts the Coder pages).

## Prediction
- OLD reads >= 8.3 (reproduces round 24 within 7%) and NEW reads <= 7.2:
  the gap is CODE introduced after 705934e; next round bisects the commit range.
- falsifiers: OLD also reads <= 7.2 (then 8.908 was an environment high and the
  code is not regressed; the target ladder must be re-based on a reproducible
  number); OLD and NEW differ by < 5% at >= 8.3 (then the gap was environment
  in rounds 30-36 and is gone).
- byte identity: both arms sha256 b3d28506bea89b19, else the arm is void.
Magnitude for the KPI if NEW is fixed by the bisect: back to ~8.9, i.e. +0 against
the recorded best; the round's value is attribution, not a new high.

## Addendum before measuring (2026-12-06 20:06Z) -- protocol pinned, predictions unchanged
Round 24's environment, reconstructed from benchmarks/v41/state.json rows 2482 (D)
and 2653 (row 229):
  D = trio (EXPERT_CACHE=0 MOE_SLAB=0 PIN_WINDOWS=1 DEVICE_ROUTE=1)
      + MERGE=1 PHASE_ATTN_OUT=1 PHASE_ATTN_HEADS=1
  + PIN_EXPERTS=1 SERVE_BATCH=1 BATCH_PROJ=1 BATCH_CHAIN=1 BATCH_CHAIN_PROJ=1
    CHAIN_B_SHEXP_N=1 PREFIX_CACHE=1 PREFIX_DISK=/Volumes/Data/coder/v41-prefix COST=1
  (all DS4_V41_-prefixed), the "2-minute snapshot loop".
Both arms run exactly this. Note for the reading: rounds 34-36 ran with
EXPERT_CACHE=96 (bench/v41_slots.py's default) and batch walls of 763-1112 s,
not D's EXPERT_CACHE=0 and the ~2-minute snapshot loop. If NEW reads ~8.9 under
this env, the 5.9-6.7 "regression" was a protocol drift, not code and not warmth
(the third falsifier above).

Correction to the addendum, still before measuring (20:09Z): PIN_EXPERTS pins the
expert cache, which is meaningless at EXPERT_CACHE=0, and bench/v41_slots.py has
defaulted to 96 since the 2026-11-12 protocol amendment. Round 24 therefore ran
EXPERT_CACHE=96 with D's other flags; both arms here leave it at that default.
The EXPERT_CACHE=96-vs-0 remark above does not explain anything and is withdrawn.

## Observed (2026-12-06 20:08-20:58Z, lease held, :8017 not running, no other ds4/llama tenant)
- prewarm: 72.44 GB in 262.8 s (all experts + dense + 375 per-token rows).
- arm 1 OLD (705934e) and arm 2/3 NEW (HEAD) under the round-24 environment: every
  slot fails after the first token, "decode fault after 1 tokens: no finite logit
  (NaN/Inf) -- faulted command buffer". Both builds fail identically, so no C4.
- without the prefix snapshot the PREFILL faults the same way (rules out the
  2026-11-24 snapshot).
- single-slot flag bisection (NEW, snapshot on, 8 tokens):
    PIN_WINDOWS=1 alone        ok, 0.044 tok/s (no slab, cold)
    DEVICE_ROUTE=1 alone       ok, 0.149 tok/s
    MOE_SLAB=0 alone           FAULT
    trio, D, D+PIN_EXPERTS     FAULT
  => DS4_V41_MOE_SLAB=0 is sufficient to fault, on the build that read 8.908.
- host state: 47.9 GB wired with no process accounting for it; IOAccelerator
  "Alloc system memory" 107.2 GB; iogpu.wired_limit_mb = 0 (default); several
  <defunct> processes 1-2 days old; last boot 2026-11-27 21:38. Rounds 34-36
  (2026-12-01) ran config D (MOE_SLAB=0) without faulting, so this is recent.

Verdict: inconclusive. The code-vs-environment question is answered for TODAY's
host -- the old code faults too, so the present failure is environmental -- but
C4 could not be read for either arm. Leading hypothesis (unverified): ~48 GB of
leaked GPU-wired memory plus MOE_SLAB=0's no-copy expert windows (66 GB) exceed
the default GPU wired budget. Next: reclaim the wired memory (find the holder, or
reboot -- user's decision), confirm MOE_SLAB=0 no longer faults, then rerun the
ABBA exactly as pinned above.

## Recheck (2026-12-06 21:22Z, quiet host, lease held)
Single slot, NEW, snapshot, DS4_V41_MOE_SLAB=0 alone: FAULT again. The server log
shows the failing step took 77357.6 ms wall against 85.8 ms GPU-busy -- the
command buffer sat ~77 s waiting, i.e. it was killed by the GPU watchdog while
its no-copy expert windows paged in from the USB disk, not by a numeric error.
MOE_SLAB=0 binds the mmap'd file directly; it is only viable while the 66 GB of
expert pages stay resident. At 20:13 a full prewarm ran right before arm 1 and
it still faulted, so the pages did not stay resident: with ~43-48 GB of
driver-held wired memory (IOAccelerator "Alloc system memory" 40-46 GB while
"In use" was 0.03 GB, no live or dead client owning it) plus the 27.7 GB expert
cache, 66 GB of expert pages no longer fit in the page cache of a 128 GB box.
On 2026-12-01 (rounds 34-36) the same config ran; the wired pool is the change.
Unverified until the pool is reclaimed (reboot is the only reclaim I know of
without sudo); then re-run this recheck before the ABBA.

## Second recheck and a retraction (21:29Z) -- before the ABBA rerun
- wired memory is back to 3.3 GB (the 43-48 GB pool was reclaimed by the driver
  on its own), so the "leaked wired pool" story is not needed for what follows.
- MOE_SLAB=0 + EXPERT_CACHE=0 (single slot, no prewarm): NO fault; first step
  281.9 s (cold USB page-in), 8 steps at 35.5 s/step. So the 282 s step was not
  killed by any watchdog, and the 21:22 "watchdog" reading is WITHDRAWN. The
  fault is the COMBINATION MOE_SLAB=0 + EXPERT_CACHE=96.
- v41_bridge.rs:12872: PIN_EXPERTS pins the no-copy expert WINDOWS (the
  MOE_SLAB=0 path) into the residency set; it does not touch the expert cache.
  So PIN_EXPERTS is meaningful at EXPERT_CACHE=0, and the 20:09Z "correction"
  (round 24 ran EXPERT_CACHE=96) is RETRACTED: round 24 ran D as defined, with
  EXPERT_CACHE=0. Rounds 35-36 ran EXPERT_CACHE=96 (their notes say so) --
  a protocol drift, which is the third falsifier's explanation.
Rerun: ABBA exactly as pinned in the first addendum, EXPERT_CACHE=0.

## Observed, ABBA rerun (2026-12-06 21:29-21:46Z, lease held, EXPERT_CACHE=0 = D as defined)
prewarm 21:29-21:35 (rc 0). Four slots, 128 tokens, snapshot loop:
| arm | build | C4 | batch wall | host |
|---|---|---|---|---|
| 1 | OLD 705934e | 7.624 | 72.2 s | quiet |
| 2 | NEW HEAD    | 8.460 | 65.8 s | quiet |
| 3 | NEW HEAD    | 6.317 | 84.6 s | load rising |
| 4 | OLD 705934e | 1.203 | 428.8 s | load 10-17: another session's h3work/fit_bsl_pose.py (python3.11, x3) + Spotlight |
All four arms byte-identical, sha256 b3d28506bea89b19, identical across slots.

Reading: the clean pair (arms 1-2) has NEW 11% ABOVE OLD, so there is no code
regression after 705934e: the prediction (OLD >= 8.3, NEW <= 7.2) is FALSIFIED.
Arms 3-4 are contaminated by a CPU tenant that arrived mid-run and are not used
for the comparison. NEW at 8.46 is within 5% of the 8.908 best; the 5.2-6.7
readings of rounds 30-36 were taken with EXPERT_CACHE=96 (bench/v41_slots.py's
default), which is not config D, and MOE_SLAB=0 + EXPERT_CACHE=96 now faults
outright. The gap was protocol drift, not code and not page-cache warmth.

Verdict: no-effect on the KPI (8.46 < 8.908 best), prediction unrealised, cause
attributed. Protocol fix for every later round: the KPI reader must export
DS4_V41_EXPERT_CACHE=0 with D (v41_slots.py's 96 default silently breaks D).
Next: re-take C4 on a quiet host with D + EXPERT_CACHE=0 + BATCH_ATTN_OUT=1
(round 34's +12.9% lever, measured only under the drifted protocol).
