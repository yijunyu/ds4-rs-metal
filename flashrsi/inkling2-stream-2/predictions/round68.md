# Round 68 - name round 67's prefill fault, or stop calling it a fault

Written 2026-12-19, before the run. Numbered 68: 67 is recorded (`d18c53d`).

## What round 67 left

Round 67 settled what it asked: both selftest arms read `0.000e0`, the stat
line read `884 cmd buffers, 2,340 kernels` a token, and `mix_apply`'s 96
buffers merged into `mix_weights`. But run 2 then faulted with

```
prefill: non-finite logits
```

and the server's four fresh-session retries all faulted the same way, 3,290 s
of them, so no KPI was recorded. The fault appeared only after the tier had
grown to **80.0 of 80.0 GB wired** during run 1's decode. Two explanations were
left standing and the instrument could not separate them:

* **A.** the chained `mix` is wrong in a state run 1 did not reach.
* **B.** something underneath faulted - a GPU page fault, an OOM, a timeout -
  and the engine never looked.

## Why B has a named mechanism and nothing was watching for it

`deferred.rs:75` already records this crate's own finding, from the 40-layer
single-command-buffer case: an errored command buffer **leaves its output
buffers zero**. `assert_cb_ok` and `cb_error_info` exist there for exactly that
reason. The inkling2 path has **five** commit/wait sites - `run_groups`,
`run_batch`, `run_chained`, and the two expert encoders - and through round 67
every one of them called `wait_until_completed` and then read the buffer
without ever reading `cmd.status()`.

That closes the gap from a fault to this exact symptom: zeros in `wb`/`ib`
reach `mixa`, which normalises by them, and the first `0/0` is a NaN that
propagates to the head. A GPU fault and a wrong kernel produce the SAME
message, and round 67 could not tell them apart.

Second gap, in the selftest itself: both of its `mix` arms run at **nq=1**.
Production calls `mix` with **nq=3** on every global layer
(`let nq = if global { 3usize } else { 1usize }`), and nq is the one dimension
the chained form's dispatch sizing depends on. The production shape has never
been compared against the oracle.

## The change - instrument only, no arithmetic

1. `cb_check` after every one of the five waits: counts command buffers that
   did not reach `Completed`, prints the first with its site and NSError code
   (2 Timeout, 3 PageFault, 5 InnocentVictim, 8 OutOfMemory), and never panics,
   so the run shows whether a fault is a one-off or every buffer thereafter.
2. The prefill bails with the **layer** that first held a non-finite
   activation, and at the head with the **stage** - mix, norm, or logits -
   each carrying the fault count.
3. A third selftest arm at **nq=3**, the production global-layer shape.
4. `INKLING_MIX_ORACLE=1` routes production `mix` through the retained
   two-command-buffer form, so round 69 can A/B the chained form on ONE build.

No kernel, no dispatch size and no arithmetic changes. The chained form stays
the default and stays what is measured.

## Declared condition, not a control

Another lane's `llama-server` (Inkling-2-Mini, port 8022, started 07:13) holds
**25.3 GB** on this host and is not this campaign's to stop. Round 67 ran with
no such tenant. So this round is **not** a clean A/B of machine state against
rounds 65 and 67: every per-buffer ms and the KPI itself are confounded, and
the round is not interpreted on them. Its load-bearing predictions are the
ones a tenant cannot move: exact counts, selftest arms, fault codes, and which
stage holds the first non-finite value.

## Predictions, with the witness that decides each

P1. **The nq=3 arm passes at or below 1e-6.** Witness: `mix chained vs two
    command buffers, nq=3: worst relative`. This is the first time the chained
    form is compared at the shape production uses.

P2. **If the prefill faults again, at least one command buffer reports a
    non-`Completed` status BEFORE the first non-finite value**, and the bail
    names a layer or a head stage with a non-zero fault count. Witness: the
    `COMMAND BUFFER FAULT #n at <site> (code=...)` line and the bail text.
    This is explanation B, and the code names which of page fault, OOM and
    timeout it is.

P3. **The counts are unchanged by the instrument**: `884 cmd buffers, 2,340
    kernels` a token. A status read is one `objc` message, no buffer and no
    dispatch. Exact integers.

P4. **KPI: not load bearing, and this round cannot make it so.** A 25 GB
    tenant plus a 20.3% pooled relative sd (`ab57ffc`) leaves nothing to
    resolve. Recorded with its n and spread if three runs complete; `null`
    with the fault text if they do not.

## Falsifiers

- F1: **the nq=3 arm fires.** The chained form is wrong at the production
  shape, round 66's lever retires, `mix` reverts to `mix_two_buffers` as the
  default, and round 67's fault has its cause in explanation A.
- F2: **the prefill faults again with ZERO command buffer faults**, and the
  bail localises the first non-finite value to a layer or a head stage. Then
  the output buffers were delivered intact and the defect is arithmetic or
  session state, not a silent GPU fault; round 69 A/Bs `INKLING_MIX_ORACLE=1`
  on this build.
- F3: **three runs complete with no fault at all.** Round 67's fault was
  machine state, not the engine; the KPI is recorded (confounded) and round 69
  returns to the lever, carrying the instrument.
- F4: **a fault fires in the SELFTEST**, before any prefill. Then the host is
  refusing GPU work outright and the round is void, not interpreted.

## What this round cannot do

It cannot move the KPI, and with a 25 GB tenant on the host it cannot even read
it cleanly. It exists to turn `prefill: non-finite logits` from a symptom with
two explanations into one with a code, a site and a stage.

---

## Amendment, 2026-12-19, before the run: a named mechanism for B, read out of the source

The window is still refused (another lane holds 25.9 GB; see
`notes/round68-blocked-on-the-lease.md`), so the waiting time went into the
source. Three things came out of it, and they sharpen P2 rather than replace
it.

**1. The `n_states > 16` early return is NOT the cause, and is eliminated.**
`mix_weights` returns without writing `weights` or `invs` when
`n_states > 16u`, and `mix_apply` would then read an uninitialised buffer -
zeros on a fresh page, garbage on a recycled one, which would have explained
"run 1 fine, run 2 NaN" exactly. It cannot happen here: the model's own
metadata reads `inkling2.attn_res.block_size = 6` over
`inkling2.block_count = 48`, so `(0..il).step_by(6)` yields at most 8 blocks
and `ns = states.len() + 1` never exceeds **9**. Read from the GGUF header, no
device needed.

**2. The GPU reads the model file's pages directly, by default.**
`BindPolicy::from_env` is `_ => Self::NoCopy`, and both the prefill
(`inkling2_session.rs:2320`) and the decode expert path bind expert slices with
`new_buffer_with_bytes_no_copy` **over the model mmap**. Nothing is copied: the
command buffer dereferences file-backed pages.

**3. That closes the chain for run 2.** Round 67's run 2 re-prefilled 1135
tokens, binding ~133.9 GB of mmapped slices no-copy, while the tier held
**80.0 GB wired** on a 131 GB box. The OS cannot keep those pages resident
against an 80 GB wired floor, the GPU is handed buffers over them, and this
crate already records what an errored command buffer leaves behind: zeros.
Zeros into the next normalisation are the non-finite logits. Run 1 never saw
it because the tier was 3.8 GB when its prefill ran - the log says so.

### P2 is therefore sharpened to a site and a code

P2'. **The first fault is at the `prefill expert encoder` site**, with NSError
code **3 (PageFault)** or **8 (OutOfMemory)**, not at `run_groups`,
`run_batch` or `run_chained`. Witness: the `COMMAND BUFFER FAULT #n at <site>
(code=...)` line. If the first fault is at one of the three generic sites
instead, the no-copy binding is not the carrier and the mechanism above is
wrong.

### And it names round 69's arm, which already exists

`INKLING_EXPERT_BIND=copy` is in the code today (`bind_slice`'s `Copy` arm).
It forces the host to page each slice in and hand the GPU an owned buffer, so
if the mechanism holds, the fault disappears under it and the cost is the
per-expert copy round 61 removed. That is a single-variable A/B on this build,
and it is round 69's if P2' lands - not this round's, which still has to see
the fault with an instrument attached.

---

## Second amendment, 2026-12-19: the branch `cb_check` could not see

Still no window. Reading the instrument against the mechanism exposed a hole in
the instrument itself.

`cb_check` only sees a command buffer that **errored**. It cannot see a Metal
allocation that was **refused**: a failed `newBufferWithLength:` returns nil,
objc answers nil with zeros, the encoder binds an unbound slot, and the kernel
reads zeros - the same symptom, with no command buffer in status `Error`
anywhere. Under an 80 GB wired tier that is a live possibility at every
`new_f32`, every activation upload and every one of the ~13,415 expert slices
the prefill binds. Had round 68 run as first written, a refusal would have
printed `0 command-buffer faults` and F2 would have been read as "the buffers
were delivered intact" - the exact opposite of what happened.

So `alloc_check` now tests every allocation on this path - `new_f32`,
`act_buf`, `wbuf`, and both expert bind sites - against the bytes it asked
for, and the counts go in the same places as the fault counts.

**Its premise is verified, not assumed.**
`tests/inkling2_alloc_refusal_shape.rs` asks this device for one byte past
`maxBufferLength` and reads the answer: `maxBufferLength 86586540032 B; asking
for 86586540033 B gives length 0 B, contents null = true`, while a healthy
4 MB buffer passes the same test. A refusal is therefore visible from Rust as
length 0 / null contents, which is what the guard tests. No command buffer, no
kernel, no dispatch: the test cannot disturb the tenant holding the host.

### P2 now has three outcomes, not two

P2a. **A command buffer errored**: first fault at `prefill expert encoder`,
     code 3 or 8 - the no-copy mmap binding is the carrier (the first
     amendment).
P2b. **An allocation was refused**: `N refused allocation(s)` with the site
     and the byte counts, and zero command-buffer faults - the host would not
     hand out the buffer, and the zeros came from an unbound slot.
P2c. **Neither, with ~884 status reads a token**: the buffers were delivered
     and read back intact, and the defect is arithmetic or session state.
     Only this branch sends round 69 to `INKLING_MIX_ORACLE=1`.

Round 67 could not have told these three apart. That is the whole of what this
round buys, and it is now buyable with one window.

---

## NEVER MEASURED — the campaign was cancelled 2026-12-19

The user cancelled this goal on 2026-12-19 while the round was still waiting for a
device lease, so P1, P2a/P2b/P2c and P3 above were never evaluated against a run.
Nothing in this file is credited or refuted. The attempt is in the SIM as
inconclusive; see `../CLOSED.md`.

---

## REOPENED 2026-12-20 by user instruction — third amendment, before the run

The campaign was reopened (`2720743`). The round is run as written: P1, P2a/P2b/P2c
and P3 stand unchanged. Two declared conditions have MOVED since the round was
written, and both are recorded here before the run rather than read off it after.

**1. The tenant is gone; the lease is granted.** `crsi device acquire
inkling2-stream-2 --host ultrahub --slots 1` succeeded at 07:25Z, the first time
since 2026-12-18. `top -o mem` shows no `llama-server` and no model-sized process
on this host: the largest tenant is `apfsd` at 147 MB, wired pages 120,587 x 16 KiB
= 1.84 GB, swap total 0.00 M. The 25.3-25.9 GB tenant the round declared is not
present. So the confound the round declared itself unable to interpret around is
ABSENT — but that does not promote P4, because of condition 2.

**2. The page cache is COLD, and this is a NEW condition no earlier round ran under.**
The host rebooted 5 h 38 m ago and `/Volumes/Data` was NOT MOUNTED when this session
started — it was mounted by hand at 07:23Z, so not one byte of the 190,584,243,104 B
shard set has been read since boot. Every measured reading in this campaign
(0.184 through 1.033) was taken over a page cache warmed by hours of prior reads;
the campaign's own finding is that the drive's cold ceiling is ~0.154 tok/s. A KPI
read here therefore measures the drive, not the engine, and P4 stays NOT LOAD
BEARING for a second and different reason. **If a number comes back it is recorded
as cold-cache and is not comparable to rounds 60-65.** It must not be entered as a
new best or a regression.

Shard set verified before the run: five files, 190,584,243,104 B total, exact match
to the registered figure.

**What cold cache does to the load-bearing predictions.** P1 and P3 are counts from
the selftest and the stat line and cannot move. P2' is if anything made MORE likely
to fire, not less: the no-copy binding hands the GPU buffers over file-backed pages
that are now guaranteed non-resident, which is the mechanism's own precondition.
A fault here is therefore weaker evidence that an 80 GB wired tier is what refuses
them, and the round will say so if P2a lands — the carrier would be named, the
80 GB clause would not be.

---

## STOPPED 2026-12-20, STILL UNMEASURED

The reopened round ran for about one second. The lease was granted (07:25Z), the
shard set verified, the server loaded the model and printed its first
`ds4-kvstats prompt=1135 prev=0 common=0` line — then the user stopped the campaign
to work on pi-agent / qwen4-37b-a3b-mlxfast, and the run was terminated during run 1's
prefill, before the expert tier grew past baseline.

Nothing above is credited or refuted. P1, P2a/P2b/P2c and P3 remain unevaluated, for
the second time and for a different reason: round 68 was blocked by a device lease on
2026-12-18/19 and by a change of priority on 2026-12-20.

Host left clean: wired back to 1.88 GB, swap 0.00 M, a 2048x2048 Metal matmul passes,
`crsi device status --host ultrahub` probes chip 0 at 0/131072 MB, lease released.

---

## MEASURED 2026-12-25/26 — continued by user instruction, three runs complete, no fault

After the 2026-12-20 stop, the user instructed a continuation on 2026-12-25. The round ran on
the frozen protocol and reader (`--runs 3`) under a granted ultrahub lease; the shard set
verified (190,584,243,104 B, five shards), and the charter, target and reader were unchanged.
All three measured runs completed with reader exit 0:

| run | step(engine) ms | tok/s | state |
|---|---:|---:|---|
| 1 | 5326.42 | 0.188 | cold; 42,241 expert cache hits / 6,911 misses (85.9%) |
| 2 | 813.04 | 1.230 | warm; 49,152 hits / 0 misses (100.0%) |
| 3 | 829.16 | 1.206 | warm; 49,152 hits / 0 misses (100.0%) |

Median step 829.16 ms = **1.206 tok/s** (KPI reader printed 1.206, exit 0), n=3. The tier
peaked at **72.4 of 80.0 GB pinned and wired** (0 mlock failures) and never reached the
80.0 GB state of round 67. Every run/token read **884 command buffers, 2,340 kernels and
884 status reads** exact (113,152 / 299,520 / 113,152 per 128-token run), with **0
command-buffer faults and 0 refused allocations** across the selftest, warm-up and all three
measured runs. Selftest: 3 rms norms `0.000e0`; mix chained vs two command buffers `0.000e0`;
mix chained vs two command buffers, nq=3 `0.000e0`; 10 command-buffer status reads, 0
fault(s), 0 refused allocation(s).

- **P1 REALISED**: the nq=3 selftest arm read worst relative `0.000e0` <= 1e-6.
- **P2a/P2b did not occur**: 0 command-buffer faults and 0 refused allocations. **P2c's
  count clause held** exactly (884 status reads a token). **F3 fired**: all three measured
  runs completed with no fault at all, so round 67's `prefill: non-finite logits` did not
  reproduce. Because the fault-conditioned defect branch was not reached, round 69's declared
  `INKLING_MIX_ORACLE=1` route did not trigger.
- **P3 REALISED**: 884 command buffers, 2,340 kernels and 884 status reads a token, exact.
- **P4 HELD as declared**: the KPI is recorded with n=3 and spread but is NOT load-bearing
  and is not entered as a new best or regression (cold run 1; cold-cache amendment and the
  20.3% pooled relative sd). The 80.0 GB no-copy-binding state was not reached (72.4 GB
  peak), and `INKLING_MIX_ORACLE=1` was not run.

Recorded in the SIM as attempt 1 of the round 68 entry (`5af7bd6`). `crsi go` reports the
contract's STOP state (rounds 62, 63, 68 counted as no realised prediction); the campaign is
not active.
