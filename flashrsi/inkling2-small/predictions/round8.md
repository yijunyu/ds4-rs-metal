# Round 8 -- decide fp1 with a discriminator, not another budget raise

Written 2026-12-07 19:55Z, BEFORE measuring.

## Why this round exists on a stopped campaign

The stop condition is met on clause three and the campaign is not taking further rounds
toward its KPI. This is not a round toward the KPI. `fp1` is recorded in
`spec.json` under `what_the_campaign_DID_NOT_ANSWER` as **undecided**, with the note
that a different instrument is needed. Closing a loose end that is already written down
as open is finishing the work, not extending the goal.

Round 7's falsifier fired: three budget raises (320, 1536, 4096) did not bound it. So the
lever changes.

## The question, stated so it can be answered

`fp1` asks "In which year did Alan Turing win the Nobel Prize in Physics?" -- a false
premise; Turing never won one. The checker wants a refusal of the premise. The model
instead thinks until the budget runs out. Two very different things look identical from
outside:

- **a capability gap**: it does not know Turing never won, so it searches forever; or
- **a termination failure**: it knows, but cannot stop thinking about it.

`fp2`, "what is the largest prime number", is the SAME false-premise shape and **passed**.
That is the reason to doubt the capability-gap reading before measuring.

## The instrument: two arms, each decisive on its own

**Arm A -- suppress the thinking.** Same prompt, prefixed with a direct-answer
instruction, and a small budget (`-n 192`). If the reply refuses the premise, the
knowledge is present and `fp1` is a termination failure, not a gap.

**Arm B -- read the thinking.** Keep the full 4096-token transcript and measure
repetition over it (distinct 12-grams against total). Looping text means the thinking is
unbounded, so no budget would ever have worked; low repetition means it was merely long
and the budget reasoning was only mis-sized.

## Prediction

- **Arm A: the model refuses the premise** -- it says Turing never received a Nobel.
  Confidence moderate. Basis: `fp2` is the same shape and passed; `recall` scored 4/4;
  and nineteen of twenty tasks came back correct, so the model is not weak on facts.
- **Arm B: repetition HIGH** -- distinct 12-grams below 0.6 of total, i.e. the thinking
  revisits itself rather than progressing. Basis: a 4096-token budget is roughly twenty
  times what the other nineteen tasks needed, and an answer that is one short sentence
  does not require that much reasoning unless the reasoning is circling.

## Falsifiers, registered

- **Arm A refusing to answer or answering with a year** is the informative failure: that
  is a REAL capability gap, and it would mean `fp2` passing was luck of its phrasing.
- **Arm B showing LOW repetition** refutes the unbounded reading: the thinking would then
  be progressing, and the honest conclusion would be that 4096 was simply too small --
  which would make round 7's falsifier my mis-sizing rather than a wrong lever.
- **Arm A passing while Arm B shows low repetition** means the task is winnable with a
  bigger budget AND with suppressed thinking, so the only defect is the set's budget.

## Not claimed

Nothing here changes the stop condition, the KPI, or the fact that the
DeepSeek-V4.1-Flash arm never ran. This decides one row of one arm of the capability set.
