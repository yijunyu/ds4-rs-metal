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
