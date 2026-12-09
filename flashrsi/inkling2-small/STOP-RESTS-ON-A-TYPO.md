# The stop rule fires on a mis-numbered round — OPEN, the operator's call

Measured 2026-12-09, after the field migration. **Not acted on**: correcting a round number rewrites
the identity of an attempt an earlier session recorded, in a memory that is append-only.

## What the scorer compares

The contract stops after "2 consecutive rounds with no realised prediction", and `crsi go` names
**round 87 and round 9013**. Those two are **41 attempts apart**:

| | round number | position in stored order |
|---|---|---|
| the campaign's real last attempt | 87 | 88 |
| the one the scorer pairs with it | **9013** | **47** |

Round 9013 sits between rounds 46 and 47 in the file, so it was recorded in the middle of the
campaign and its number is a typo — most likely for 47, which the next attempt then took. **The
scorer orders the series by round number**, so a four-digit typo promotes a mid-campaign round to the
end of the campaign and makes it the comparison partner for the latest one.

## What the real chronology says, after the migration

Written before measuring: moving the seven entries that say *untested, not refuted* out of
`unrealised` should empty round 86's, leaving it with four held claims, so the real last two rounds
would no longer both lack a realised prediction — while the scorer, comparing 87 with 9013, would
**still** fire, because both of those keep a non-empty `unrealised`. **Measured: exactly that.**

| | realised | unrealised |
|---|---|---|
| round 86 | 4 | **0** |
| round 87 | 3 | 1 |

So on the campaign's actual sequence the stop condition **no longer holds**. It holds only through
the typo.

## Why this is not being fixed here

Three reasons, and the first is sufficient. The attempt was recorded by an earlier session, and
renumbering it edits another session's record. Second, any rule that depends on recency is computed
on whichever rounds the numbering puts last, so the fix belongs with the numbering convention rather
than with one record. Third, a round number that cannot be a typo is a tool-side guard — a four-digit
round in an 89-round campaign is detectable — and that guard lives in a binary three workstreams
share.

**The decision is whether this campaign is stopped.** On the evidence it is not, and it was stopped
for a reason that is an artefact. The closing answer about the model does not depend on this: that
rests on measurements, not on the tally. See CLOSING-ANSWER.md and SCORER-CONVENTION-COLLISION.md.

**Not recorded as a round.** The campaign is stopped under its contract, and adding a round to a
stopped campaign is the operator's decision, not a session's.

## How far this reaches, and the principled fix

Swept every campaign in both trees. **Five of twenty-seven have round numbers that disagree with
their stored order**, and the honest size of the disagreement is small — the fewest elements that
must move, rather than the count that a single displacement shifts along behind it:

| campaign | attempts | fewest misplaced | which |
|---|---|---|---|
| tilers-fable | 140 | 1 | 117 sits where 96 belongs |
| inkling2-small | 89 | 2 | 9013, and one near 8/9 |
| v41-flash-decode-fable | 42 | 2 | 16, 20 |
| v41-flash-decode | 57 | 2 | 16, 20 |
| v41-flash-decode | 20 | 5 | 1, 5, 8, 17 |

A first pass counted 19 to 44 "out of place" per campaign. **That metric was wrong by an order of
magnitude**: inserting one displaced element shifts every element after it, so a long contiguous run
of "moved" rounds is the signature of a single error rather than of many.

**The fix belongs to the ordering, not to any record.** An attempt's `provenance` carries
`benchmark`, `domain`, `policy` and `round` — **and no timestamp**. There is no date anywhere in an
attempt. So the append-only stored order is the only chronology the record has, the round number is
derived metadata that can drift from it, and **a mis-numbered round cannot be detected from within
the record except by comparing it against stored order**. A rule about consecutive recent rounds
should therefore read the stored sequence, which cannot be typed wrong, instead of sorting by a
number that can.

Only `inkling2-small` was checked for whether the misordering changes a decision. The other four are
other lanes' campaigns and are reported, not touched.
