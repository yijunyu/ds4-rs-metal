# The prediction scorer and these records disagree about one field — READ BEFORE QUOTING ANY TALLY

**Status: OPEN. The operator's decision, not a round's.** Recorded 2026-12-09.

`crsi go` currently reports **9 realised, 68 unrealised, 12 inconclusive of 89 checked** for
`inkling2-small`, and the stop rule has fired on "2 consecutive rounds with no realised prediction".
**Both numbers are artefacts of a field used two ways.**

## The collision

A scoring change landed **mid-campaign** (commit `84540d9c56`, 2026-12-09). It made named claims
outrank the metric: if `observed.unrealised` is non-empty, the round counts as a failed prediction,
on the reading that the field holds *the recorder's own claims that the measurement refuted*.

**These records use it for the opposite thing**: `observed.realised` holds what held, and
`observed.unrealised` holds **the pre-registered alternative branches the measurement ruled out** —
"F2 refuted", "F3 refuted decisively". Naming refuted alternatives is a property of a *good*
prediction, not a failed one.

## The measurement that settles which reading the records follow

| attempts | naming both held and refuted claims | naming ONLY refuted claims | naming none |
|---|---|---|---|
| **89** | **79** | **0** | 10 |

**The zero is the proof.** If this field meant "my claims that failed", some rounds would show a
prediction that failed outright. None do, across 89 attempts — because the field was never used that
way here. So the scorer marks **79 of 89** rounds failed for carrying the evidence that they were
tested properly.

## What this does and does not say about the campaign

It does **not** change any measurement or any verdict. The rate answer stands on its own numbers.
What it invalidates is **every aggregate prediction tally**, in both directions across time:

- the **previous** scorer over-credited (a hand count found 6 where it reported 25), because it read
  only the sign of a numeric `delta`, and many rounds carried prose deltas;
- the **current** scorer under-credits, by reading refuted alternatives as failed claims.

**Neither tally should be quoted.** A hand count against the round's own prediction file is the only
figure to trust until this is resolved.

## Options, with their costs

1. **Separate the fields** — add an explicit `observed.refuted_alternatives`, and have the scorer read
   only genuine claim failures from `unrealised`. Touches the shared binary on PATH that other lanes
   use, and needs every existing record migrated or the tally stays wrong.
2. **Annotate the records** — leave the scorer, mark the 79 attempts' convention. The memory is
   append-only, so this is annotation rather than rewriting, and it is 79 edits.
3. **Leave both, quote neither.** This file is that option made explicit.

## The method failure underneath, which is mine

The governing rule says: *never change the verdict rules from inside an object-level round; a rule
changed mid-campaign makes the rounds on either side incomparable.* The scoring change was committed
during a round, and it immediately re-judged 89 rounds recorded under the earlier convention and
fired a stop rule on them. **That is the exact hazard the rule names, and I caused it.** The fix to
the scorer was a real improvement; landing it mid-campaign was not.
