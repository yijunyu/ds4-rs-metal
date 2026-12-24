# v41-prefill — the final KPI, 2026-12-24

The campaign closed 2026-12-07 at round 67 without recording a closing KPI its
own contract could read. This is that step. **No new measurement was taken** —
the model is retired, the device unleased; every number is already in
`sim.json`. The arithmetic is the new part.

Independent review (fable-5.2, `family`, read-only) raised **3 P1, 7 P2, 3 P3**
against the first draft. All were verified by the author and all are accepted.
Two of the three P1 said the draft's accusations against `CLOSED.md` were
themselves wrong. This is the rewrite; the first draft's claims are withdrawn
below by name, because a closing document that quietly drops them would be
doing the thing this campaign closed on.

## WITHDRAWN: that `CLOSED.md` carries two wrong numbers

It carries neither. Both accusations are withdrawn in full.

- **"target met at round 34 (261.2)"** is correct and is quoted from the
  contract. `spec.json` `target_note_2026_12_06` reads verbatim: *"target_value
  261.0 was MET at round 34 (kpi 261.2)"*. The reading exists — round 36's
  record carries the series for rounds 31-36 as 257.3 / 218.5 / 237.3 /
  **261.2** / 254.2 / 268.3. The draft concluded round 34 had no KPI reading
  because its `observed.metric` field holds a different instrument. That was an
  inference from a field, against a number in the record.
- **"best 291.1 (round 58)"** is correct: it is the largest single reading in
  the whole campaign, and `CLOSED.md` labels it "best". The only fair criticism
  is that it is not marked as a single run of five.

The draft also placed 261.2 at round 52. It first appears at round 24.

## WITHDRAWN: the "admissible readings" rule, which the draft had backwards

The draft wrote that a same-window device reference rule was "set at rounds
43-45 and re-certified at round 60". The record says the opposite: rounds 43-45
and 60 are the rounds **judged inadmissible** for lacking such a reference
(`CLOSED.md`, `cells.json` `read-rate.evidence[1]`). The rule also governs
**engine-rate-over-probe ratios**, not KPI readings.

Applied as the draft wrote it, the rule would have excluded the draft's own
primary statistic: round 58's suite is "5 consecutive kpi_prefill_ms.sh runs
under an acquired ultrahub lease" with no same-window probe at all.

## WITHDRAWN: the trials hurdle

The draft said `crsi trials` counts 11 variants on this data, so the hurdle is
t ≥ 3. **That line belongs to a different campaign.** `crsi go v41-prefill`
prints no trials line; the 11 came from idle-latency's output, read in the same
session. No trials count is on record here.

## The readings, all of them

Three suites of five consecutive `kpi_prefill_ms.sh` runs exist, plus three
later single readings. The first draft used one suite — the highest.

| | readings | mean |
|---|---|---|
| round 48, **cold** | 233.6, 264.9, 224.6, 227.0, 230.7 | **236.2** |
| round 50, clean, no added flags | 250.3, 228.7, 262.1, 228.9, 263.4 | **246.7** |
| round 58, clean, no added flags, leased | 253.2, 291.1, 252.1, 286.0, 286.1 | **273.7** |
| rounds 62, 63, 67, paired | 236.0, 267.3, 258.3 | 253.9 |

**The first draft headlined 273.70, the highest of the three suite means, while
accusing `CLOSED.md` of quoting the best arm of five. It is the same error, one
level up, and it is the reason this document exists in a second version.**

Rounds 62 and 63 are also not fully leased: round 66 records that each began a
~22-minute run with ~7 minutes of lease remaining. Only round 67 ran under
`leased_run.sh` throughout.

## The closing number

Rounds 50 and 58 are the same configuration, so they pool:

| set | n | mean | se | vs **261** | vs **324** |
|---|---|---|---|---|---|
| round 50 + round 58 | 10 | **260.19** | 7.06 | −0.81, **t = −0.11** | −63.81, t = −9.03 |
| all 13 | 13 | 258.73 | 5.72 | −2.27, t = −0.40 | −65.27, t = −11.41 |
| all 18, round 48 included | 18 | 252.46 | 5.12 | −8.54, t = −1.67 | −71.54, t = −13.97 |

Round 48's suite is the **cold** arm, a different configuration, so it is not
pooled with rounds 50 and 58 in the primary figure. It is listed because
leaving a suite out of a table headed "all of them" is how the first draft got
its number, and because including it does not change the conclusion — it moves
the campaign further below 261, not above it.

**Against 261 the campaign is indistinguishable from its target: t = −0.11.**
Not above it, as the first draft had it. Essentially exactly on it.

**Against 324 it is plainly short, t = −9.03**, and 324 is not a historical
footnote: `spec.json`'s `stop` clause reads *"the KPI beats the PRE-RESET
target of 324"*, and its own target note says *"The honest target is the
original 324; 261.0 is kept only as the baseline marker it is."* The first
draft never mentioned 324. Round 52 recorded that choosing between the two
targets "IS THE USER'S".

## What the spread is, and is not

Round 58's five runs split into two tight modes 13.9% apart (LOW 252.6, HIGH
287.7) doing byte-identical work, so **that suite's sd measures a mode gap, not
noise**, and the five were reads 11-15 of one long sequence rather than
independent draws — round 58's own record says so. A t built on it is therefore
weaker than it looks, which is a further reason the 1.47 should never have been
the headline.

The two-mode model also **did not replicate**: none of 236.0, 258.3 or 267.3
falls in either mode.

## WITHDRAWN: "which side of the target a run lands on is not a property of the harness"

The record says *not attributed*, not *not the harness*. Round 61 explicitly
declines the claim: *"NOT CLAIMED: that the device explains the KPI's 13.9%
split"*. Round 62 measured ~17% of device-delivered bandwidth unused and
reopened the read-rate axis, and `cells.json` still carries `read-rate` as
**open** — `CLOSED.md` calls it "the one open lever".

## The closing line

> **258.7-260.2 ms/token saved, n = 10-13, indistinguishable from the re-based
> marker of 261 (t = −0.11) and short of the contract's stop target of 324 by
> t = −9.0.** The marker itself is the mean of seven of the campaign's own
> earlier readings, so "indistinguishable from target" here means
> indistinguishable from its own baseline. Closed 2026-12-07 by the operator's
> retirement of the model, with the read-rate cell open and 8-17% of
> device-delivered bandwidth unexplained.

Target **not met** on the contract's stop clause. No `improved` is claimed.
