# v41-prefill — CLOSED 2026-12-07 at round 67

Closed by user decision: DeepSeek-V4.1-Flash is retired in favour of Inkling-2-Small,
which the user expects to be as capable. That expectation is the user's judgement and
**not a measurement in this repo** — the successor lane's KPI is to turn it into one.

`loops.json` carried `retire_requested` for this campaign from 10:43:47 today, left
active for the owning session to close at a round boundary. Round 67 was in flight at
that moment and could not be stopped: killing a Metal test mid-command-buffer wedges
the GPU until a reboot. It finished, was recorded, and this is that boundary.

## Where the number ended

| | |
|---|---|
| baseline | 556 ms/token (566,997.9 ms / 1019), KPI 0 |
| live target | 261.0 (the 324 of spec v3 was retired at round 28, measured device-bound) |
| best | 291.1 (round 58) |
| last three paired, leased | 236.0, 267.3, 258.3 |
| target met | at round 34 (261.2) — and meeting it means performing at the baseline, not beating it |

**The KPI did not improve after round 34.** Rounds 35-67 improved the *measurement* and
the guard rails, not the number. That is the honest summary and it is the campaign's
main result: a 30-round stretch whose output was knowledge about its own instruments.

## What the last twenty rounds established

- **The prefill is I/O-bound**, 87-93% of the main thread in a synchronous
  `madvise(MADV_WILLNEED)` that the engine's own `io busy %` cannot see.
- **A same-window device reference is mandatory.** The device's strided level holds
  ±2% inside a 40-minute window and moves ~8% between windows, so any ratio pairing an
  engine rate with a probe from another window is inadmissible. Rounds 43-45 closed the
  read-rate axis and round 60 re-certified it, both without such a reference.
- **With one, the engine uses 83-92% of what the device delivers**: three valid pairs at
  0.829, 0.906 and 0.922, mean 0.886, relative spread 0.105. So 8-17% is unused — and
  the spread says no single figure describes it. **This is the one open lever**, and by
  round 51's rule it is not a lever until per-run instrumentation pairs a cause to a run.
- **The pre-run device level does not predict the run.** Two pairs whose references
  differed by 1.4% produced KPIs 13% apart, so the canary idea is refuted.
- **`F_NOCACHE` does not stop reads from resident pages** — 14,504 MB/s over identical
  offsets once a plain pass had cached them. Probe validity depends on residency, not
  the flag. A run does create residency, and it decays in ~10-12 minutes.

## What this campaign should be remembered for

**Nine of the last twenty rounds corrected an instrument rather than moving the KPI, and
three of those corrected a correction.** Rounds 64 and 65 reversed each other inside one
turn. The through-line of rounds 59-62 — a cheap device probe as a mode canary — was
refuted in round 63. Eleven measurements ran with no device lease and were found six
rounds later.

The two things that worked were both procedural: **a prediction with a band, registered
before measuring** (the bands hit; every per-run point forecast failed), and **a guard
that proves it can fire** (the lease guard refused on its first real test, and the
self-certifying probe voided pair 4 before a contaminated number was reported).

Carry forward, verified in the source:
- `observed.unrealised` is an array `claim_counts` (crsi main.rs:403) already reads, and
  **any entry marks the round unrealised — stricter than the spec's "no realised
  prediction"**. It was empty for 67 of 68 attempts here while refuted claims went into
  `not_claimed` prose that no code reads.
- `cmd_sim_record` never calls `trailing_unrealised`, so a round past a fired stop still
  records; and 39 of 68 attempts had `direction: flat`, which that function can never
  judge unrealised.
- `crsi go` reported `latest 259.9 (round 23)` to the end — 44 rounds stale, because
  `latest_kpi` matches the metric string exactly.

---

## Closing KPI, added 2026-12-24 (round 68, bookkeeping)

This document was written at the round-67 boundary without a closing KPI the
contract could read. `FINAL-KPI.md` supplies it from the readings already in
`sim.json`; no new measurement was taken.

**260.19 ms/token saved, n = 10 (rounds 50 and 58 pooled, same configuration),
se 7.06.** Against the re-based marker of 261: **t = −0.11, indistinguishable**.
Against the contract's own stop target of 324: **t = −9.03, NOT MET**.

Nothing above is retracted. Two things above are refined:

- "best 291.1 (round 58)" is the largest **single** reading of five; the
  round's recorded value is the mean, 273.7, and three five-run suite means
  exist — 236.2 (cold), 246.7, 273.7.
- "target met at round 34 (261.2)" stands, and is the contract's own wording.
  A later draft challenged it and was wrong; the challenge is withdrawn in
  `FINAL-KPI.md`.
