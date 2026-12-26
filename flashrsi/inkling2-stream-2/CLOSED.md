# inkling2-stream-2 — CLOSED 2026-12-19; round 68 measured 2026-12-25/26; contract STOP

Closed on the user's instruction of 2026-12-19 (*cancel this goal for inkling2-stream-2*),
reopened on 2026-12-20 and stopped again the same day. Round 68 was later measured on
2026-12-25/26 under the user's explicit instruction to continue. The KPI, target and frozen
protocol are left exactly as registered. The contract's own stop rule now reports STOP
(3 consecutive rounds counted with no realised prediction: 62, 63, 68), and no
ds4-rs-metal campaign is active.

## Where the number ended

| | |
|---|---|
| KPI | single-stream served decode tok/s, Inkling-2-Small UD-IQ2_XXS, m1u, frozen 1019+128 protocol |
| target | 6.49 (DeepSeek-V4.1-Flash on the same instrument and host) |
| highest single reading | 1.033 (round 60) |
| best figure the goal pane carries | 0.963 (rounds 62 and 63, medians 1,037.94 and 1,038.07 ms, 0.013% apart) |
| latest recorded | 1.206 (round 68, steps [5326.42, 813.04, 829.16] ms, median 829.16 ms) — NOT load-bearing, not a new best or regression: cold run 1 and P4's cold-cache amendment |
| against target | 14.8% at 0.963, 15.9% at 1.033 |
| ledger | 44 root causes, 69 attempts, rounds 1-68, all prospective |

**The target was never within reach on this host and the campaign never claimed it was.**
The engine began with no served decode path for this model at all and ended streaming it
at about one token a second. That is the campaign's actual result: roughly a 5x rise off
the first measured 0.184 (round 27), stopping an order of magnitude short of parity.

## Round 68 — measured 2026-12-25/26, no fault reproduced

Round 68 was instrument-only: `cb_check` after all five commit/wait sites, `alloc_check` on
every allocation and expert bind, per-layer/head-stage non-finite localisation, an nq=3 mix
selftest arm, and `INKLING_MIX_ORACLE=1` for an A/B of the chained mix. It was recorded
unmeasured from 2026-12-18 to 2026-12-20 (lease refused, then campaign stopped), and measured
2026-12-25/26 under explicit user continuation with a granted ultrahub lease:

- Three measured runs completed, reader exit 0. Steps `[5326.42, 813.04, 829.16]` ms, median
  829.16 ms = 1.206 tok/s. Run 1 was cold (42,241 expert-cache hits / 6,911 misses); runs
  2-3 were warm (49,152 hits / 0 misses, 100%). The KPI is recorded with n=3 and spread but is
  **not load-bearing** (cold run 1 and the 20.3% pooled relative sd) and is not entered as a
  new best or regression.
- Tier peaked at **72.4 of 80.0 GB pinned and wired**, 0 mlock failures, so round 67's
  80.0 GB state was not reached and the 80 GB no-copy-binding hypothesis was not exercised.
- Per token, every run read exactly **884 command buffers, 2,340 kernels, 884 status reads**,
  with **0 command-buffer faults and 0 refused allocations** across selftest, warm-up and all
  three runs. Selftest arms all read `0.000e0`, including the new nq=3 production-shape arm.
- P1, P3 and P4 held; P2a/P2b did not occur; P2c's count clause held; F3 fired (three runs
  completed with no fault, so round 67's `prefill: non-finite logits` did not reproduce).
  `INKLING_MIX_ORACLE=1` was not run because the fault-conditioned branch did not trigger.
- Recorded in the SIM as attempt 1 of the round 68 entry, commit `5af7bd6`.

## What this campaign established

- **The wall is the store, not the engine.** 190.6 GB of weights on a 128 GB machine;
  every allocated placement is closed by arithmetic, and the model only loads at all
  through mapped evictable pages. The external volume measures 0.2182-0.2223 GB/s at
  10 MB random cold reads, which puts a ceiling of ~0.154 tok/s on a cache-cold token —
  the measured 0.88-1.03 is the page cache, not the drive.
- **`F_NOCACHE` does not bypass the page cache.** Probe validity depends on residency,
  not the flag. The first instrument failed its own registered self-check and had to be
  replaced by a per-sample double-read classifier.
- **Machine state exceeds every per-round effect measured so far.** Round 63 measured a
  1.3-1.5x factor between runs of ONE configuration. With n=3 and 20.3% pooled relative
  sd, a round's standard error is 11.7% — so a verdict quoted without se/t/n is
  inconclusive by construction, and several earlier ones were.
- **The pin tier and the wire budget are one lever, not two.** Equalising them is what
  rounds 61-65 were about; lowering the pin budget regressed, raising the wire budget to
  meet it did not.
- **Commit/wait sites now read `cmd.status()` and check refused allocations.** `deferred.rs:75`
  already records that an errored command buffer leaves its output buffers zero; round 68
  added the counters to every commit/wait and allocation site on this path. Measured at
  72.4 GB with 0 faults/refusals, no fault reproduced. The 80.0 GB tier state at which
  round 67 faulted remains untested with the instrument attached.
- **Decode is still commit/wait-bound.** Round 68's warm decode wall is 104-106 s over 128
  tokens, of which 76-78 s is command-buffer wait; expert encoder alone is 19.7 s across
  6,144 buffers, and the remaining ~133 ms/token host residual is unattributed. The
  in-tree notes (`notes/sizing-the-command-buffer-lever.md`,
  `notes/the-host-half-nothing-attributes.md`) price batching/de-materialising
  intermediates and a per-phase host timer as the next levers.

## The open question, for whoever continues

The round 68 instrument shows no fault and no refused allocation at 72.4 GB, so the
carrier hypothesis for round 67's `prefill: non-finite logits` is still open and was
never exercised at the 80.0 GB no-copy state. The two A/B arms exist in the tree:
`INKLING_EXPERT_BIND=copy` for the no-copy binding and `INKLING_MIX_ORACLE=1` for the
chained mix. The contract's stop rule is met (rounds 62, 63, 68), so a further round needs
an explicit user continuation (do not silently restart the contract with `crsi spec
--force`) and a fresh ultrahub lease. A round 69 must write `predictions/round69.md`
before any code change or measurement; the frozen reader and command are:

    INKLING_EXPERT_PIN_GB=80 INKLING_WIRE_GB=80 INKLING_EXPERT_CACHE=0 \
    INKLING_SITE_STATS=decode INKLING_EXPERT_STATS=1 INKLING_BATCH_SELFTEST=1 \
    python3 flashrsi/inkling2-stream-2/kpi_decode_tps.py --runs 3

The ledger is in `sim.json`; no campaign is currently active.
