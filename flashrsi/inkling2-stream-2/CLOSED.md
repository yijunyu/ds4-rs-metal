# inkling2-stream-2 — CLOSED 2026-12-19 with round 68 open

Closed on the user's instruction of 2026-12-19: *cancel this goal for inkling2-stream-2*.
No measurement closed it and no stop condition fired. The KPI, the target and the
frozen protocol are left exactly as registered, so a successor can continue rather
than re-derive them.

## Where the number ended

| | |
|---|---|
| KPI | single-stream served decode tok/s, Inkling-2-Small UD-IQ2_XXS, m1u, frozen 1019+128 protocol |
| target | 6.49 (DeepSeek-V4.1-Flash on the same instrument and host) |
| highest single reading | 1.033 (round 60) |
| best figure the goal pane carried | 0.963 (rounds 62 and 63, medians 1,037.94 and 1,038.07 ms, 0.013% apart) |
| latest measured | 0.880 (round 65) |
| against target | 14.8% at 0.963, 15.9% at 1.033 |
| ledger | 68 attempts over 44 root causes, rounds 1-68, all prospective |

**The target was never within reach on this host and the campaign never claimed it was.**
The engine began with no served decode path for this model at all and ended streaming it
at about one token a second. That is the campaign's actual result: roughly a 5x rise off
the first measured 0.184 (round 27), stopping an order of magnitude short of parity.

## Round 68 is recorded and unmeasured

Round 68's prediction, instrumentation and positive control are landed and committed; the
round was never run. From 2026-12-18 to 2026-12-19 `crsi device acquire` refused on every
attempt — ultrahub chip 0 held at 25.5-25.9 GB by another lane's `llama-server` on port
8022. That server was not stopped and the lease was not bypassed. The attempt is recorded
as inconclusive with its falsifiers unevaluated, so nothing it predicted is credited.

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
- **Nothing read `cmd.status()`.** Five commit/wait sites waited and then read their
  output buffers, and `deferred.rs:75` already records that an errored command buffer
  leaves those buffers zero. So round 67's `prefill: non-finite logits` has two
  explanations the instrument could not separate, and round 68 — the one that could —
  never ran.

## The open question, for whoever continues

Round 67 run 2 faulted with `prefill: non-finite logits` only after the tier reached
80.0 of 80.0 GB wired, and all four retries faulted the same way. The carrier hypothesis
is source-grounded: `BindPolicy::NoCopy` binds ~133.9 GB of mmapped expert slices with
`new_buffer_with_bytes_no_copy` under an 80 GB wired floor on a 131 GB box. Round 68's
instrument decides it in one run, and round 69's A/B arm (`INKLING_EXPERT_BIND=copy`,
`INKLING_MIX_ORACLE=1`) already exists in the tree.

To reopen: take the ultrahub lease, run

    INKLING_EXPERT_PIN_GB=80 INKLING_WIRE_GB=80 INKLING_EXPERT_CACHE=0 \
    INKLING_SITE_STATS=decode INKLING_EXPERT_STATS=1 INKLING_BATCH_SELFTEST=1 \
    python3 flashrsi/inkling2-stream-2/kpi_decode_tps.py --runs 3

and judge P1, P2a/P2b/P2c and P3 in `predictions/round68.md`.
