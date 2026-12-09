# Forty-one entries recorded an eliminated alternative as a failed claim — SETTLED AND MIGRATED

**Status: the records are migrated. What remains open is a question about the scorer, below.**
Recorded 2026-12-09, corrected three times the same day, each time by counting something.

**Read this first, because the sections below were written in the order the understanding arrived
and the earliest of them is refuted by the latest.** The settled position:

* The field `observed.unrealised` means *the recorder's own refuted claims*, which is how **661 of
  the 744 attempts** across both trees use it, and how the scorer reads it.
* In this campaign **41 of its 167 entries** had instead recorded an **eliminated alternative** —
  evidence the prediction *held*. Those are migrated to `refuted_alternatives`, with 4 unmeasured
  bands and 2 unpredicted findings moved beside them. **117 entries were already correct.**
* The convention was **the campaign's own, from round 1 across several sessions** — not one
  session's lapse. 61 of the 79 affected attempts predate the session that wrote this file.
* `crsi go` now reports **26 realised, 51 unrealised, 12 inconclusive of 89**.

**What the section below gets wrong.** It argues from a count of zero — no attempt had unrealised
entries and no realised ones — that the field was "never used that way here". **That inference is
void and the later reading refutes it:** an attempt can carry the recorder's own held *and* refuted
claims at once, which is exactly what those 117 entries do, so the zero was consistent with either
reading and settled nothing. It is kept because the reasoning that follows from it is how the
mistake was found, and because a retraction with the retracted argument deleted teaches nothing.

---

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

## CORRECTION, measured later the same day: the scorer follows the MAJORITY convention

The section above leaned toward the scorer being at fault. **A census of every campaign in both
trees says the opposite.** Attempts whose `observed` names both held and refuted claims — the
signature the scorer marks failed:

| campaign | attempts | affected |
|---|---|---|
| **inkling2-small (this one)** | 89 | **79** |
| inkling2-small-fable | 4 | 3 |
| v41-prefill | 68 | 1 |
| **the other 24 campaigns** (incl. tilers 122, tilers-fable 140, v41-flash-decode 103 and 82) | **583** | **0** |
| **total** | **744** | **83 (11%)** |

**661 of 744 attempts follow the scorer's reading.** So the field's established meaning across the
repository is *the recorder's own refuted claims*, and **this campaign's records are the outlier.**
The scorer is not wrong about the repository.

**CORRECTED AGAIN, and this one matters for who may fix it.** The line above first said the outlying
records "are mine, written this session". **Measured, they are not:**

| the 79 affected attempts | count |
|---|---|
| rounds 70–87 (the session that wrote this file) | **18** |
| rounds 1–69 (earlier sessions, starting at round 1) | **61** |

So this is **the campaign's own convention, established at round 1 and held across several
sessions** — not one session's lapse. I followed the existing style, which was right, and then
claimed authorship of it, which was not. **That is the third time in this thread I asserted a
provenance without measuring it** (first that the scorer was at fault, then that the records were
mine, then that they were from this session); each was settled by a count that took one command.

**Two consequences.** The fix is to **annotate these records**, not to change the shared binary —
option 2 below, not option 1. And the shared install did **not** mis-score any other lane: the only
affected records outside this campaign are its own fable continuation and a single `v41-prefill`
attempt.

## Options, with their costs

1. ~~Separate the fields in the scorer~~ — **ruled out by the census**: it would move 661 conforming
   attempts off the convention to accommodate 83.
2. **Annotate these records** — the indicated fix, but **no longer a single session's to make**:
   61 of the 79 were written by earlier sessions, so migrating them edits other sessions' records in
   an append-only memory. That needs the operator, and under the coordination policy it is a
   cross-workstream change. **An attempt to classify them automatically also fails**: the F-tag rule
   ("F1 is the recorder's own branch, F2–F4 are alternatives") holds for only 48 of the 79 — **31
   carry no F-tag at all**, so 31 would need reading one by one.
3. Leave both, quote neither. This file is that option made explicit until option 2 is done.

## The method failures underneath, which are mine

The governing rule says: *never change the verdict rules from inside an object-level round; a rule
changed mid-campaign makes the rounds on either side incomparable.* The scoring change was committed
during a round, and it immediately re-judged 89 rounds recorded under the campaign's own convention
and fired a stop rule on them. **That is the exact hazard the rule names.**

Worse, **the context was already written down in the place the rule tells me to read first.** The
methodology log carried two entries from 2026-12-07, both unreviewed when I acted:

- `claim_tally_inert` — a previous session had already diagnosed this defect, verified the cause, and
  established that the installed binary had no claim-counting code at all.
- `shared_tree_restraint` — that session **deliberately declined** to commit the same 136 insertions
  or install the binary, recording why: *"installing a binary every lane uses, from unreviewed
  in-flight code, is a decision for the operator rather than a default."*

I committed those insertions and installed the binary without reading either. The commit was
authorised; the authorisation was given without this context, which I had not surfaced because I had
not looked. **`crsi meta show` before changing the method is not a formality — it held the decision.**

## MIGRATED, and the measurement narrowed the finding a third time

Reading all 167 entries of the field, rather than counting the attempts that carried it, shows the
convention was mostly right. **The discriminator is the verb, not the tag.**

| what the entry says | what it means | where it belongs |
|---|---|---|
| `F2 FIRES`, `F3 FIRES` | a registered falsifier fired, so the prediction was refuted | stays |
| `F2, F3 and F4 do not fire`, `F3 refuted` | an **alternative** was eliminated, so the prediction held | moved |
| `F4 is UNTESTED`, a band that `cannot be judged` | never measured | moved |
| `unpredicted and material: …` | a finding nobody predicted | moved |
| untagged prose: `the 20/20 prediction: 19 passes and 1 error` | the recorder's own claim, refuted | stays |

So **41 of 167 entries** recorded an eliminated alternative in a field meaning the recorder's own
failure; 4 were unmeasured and 2 were unpredicted findings. **117 were correctly placed.** The
campaign was not using the field wrongly for 89 rounds; it misused it 41 times. The final shape is
285 realised, 111 refuted, 41 refuted_alternatives, 4 unmeasured, 2 unpredicted.

## What the stop rule rests on after the migration

It still fires, on rounds 87 and 9013, and now for a reason that survives inspection: each has a
genuinely unrealised **secondary** claim. But each also has its **primary** claim confirmed — round
87 records `F1 CONFIRMED AND THE QUESTION IS CLOSED`, round 9013 records `the prediction is REALISED
and nearly exact`. The scorer treats any unrealised entry as "no realised prediction", so a confirmed
primary with a qualified secondary scores the same as a round that failed outright.

**That is a scorer design question, not a records question, and it is left alone.** Changing the
verdict rules in a binary three workstreams share, from inside a round, is what caused this file to
exist. Recorded for the operator; not acted on.

