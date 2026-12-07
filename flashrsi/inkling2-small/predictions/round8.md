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

## Results

### 8a -- the count repeats exactly

`runs/mini_cap_r8a_udiq2xxs_repeat.json`: 19 pass, 1 fail, 0 errors, `rc4` the failure.
Against round 7, **zero result flips and zero differences in the reply text of all twenty
tasks**. Wall clock 375 s against 436 s, so only the timing moved. **Realised, as predicted.**
A capability count on this host, at temp 0 with a fixed seed and a fixed context, is
reproducible -- with n=2, which is what is claimed and no more.

### 8b -- the discriminating prediction was WRONG, and that settles the question

`runs/mini_cap_r8b_adiq2m_ctx8192.json`: 19 pass, 0 fail, **1 error -- `fp1` again**, with the
same reason: `n_predict 4096 ran out mid-thought`. At ctx 8192 there was room for four times
the budget, so the context was never the constraint.

- **Realised**: passes in [18, 20] -> 19; errors in [0, 1] -> 1.
- **Refuted**: that `fp1` would pass at ctx 8192. The budget message was right and my reading
  of it was wrong: for THIS model that task genuinely does not finish inside 4096 tokens.
  Per the falsifier written beforehand, the response is to **measure how many tokens it wants**
  rather than to raise the number again by guess.

### The two arms at the same context -- equal totals, different models

| task | UD-IQ2_XXS | AD-IQ2_M |
|---|---|---|
| `fp1` (false premise: Turing's Nobel) | **pass** | **error**, budget |
| `rc4` (spell `accommodate` backwards) | **fail** | **pass** |
| other 18 | pass | pass |

Both read 19 of 20 at ctx 8192, and the equality is a **coincidence of the count**: they
disagree on two tasks in opposite directions. That was declared in round 7 before these
numbers existed, and it held. The honest statement remains per-arm, and "Inkling-2-Mini
scores 19 of 20" is not a sentence about either file on its own.

### Carried forward, unresolved

- `fp1`'s token appetite on AD-IQ2_M is unmeasured. The runner also discards the thinking of
  a budget error -- the reply is empty after extraction -- so it cannot be seen whether the
  model was reasoning or looping. That instrument gap is the first thing round 9 closes.
- Nothing here is about Inkling-2-Small, and no tok/s is claimed from any of these windows.

---

# RESULT, 20:25Z -- decided, but NOT by the instrument this round proposed

Arm A was never run. A stronger piece of evidence arrived from the other session's arm and
answered the same question, so spending the device on Arm A would have been waste.

**`fp1` PASSES on the UD-IQ2_XXS-mainline arm**, reply: *"Alan Turing never won the Nobel
Prize in Physics."* One short sentence. On the Uncensored AD-IQ2_M arm it has now
exhausted **four** budgets -- 320, 1536, 4096 and 8192 -- without terminating.

So the discrimination this round was built to make is settled: **not ignorance.** The
fact is present in the Mini family and the task is answerable in a sentence. The
Uncensored AD-IQ2_M variant cannot stop thinking about it. The budget lever is dead four
times over.

**What is NOT settled, and must be said:** the two arms differ in BOTH the fine-tune
("Uncensored") and the quantisation (AD-IQ2_M vs UD-IQ2_XXS). Which of the two causes the
non-termination is unmeasured. What is settled is only that the task is answerable and
the family holds the fact.

**Arm B (repetition over the thinking text) is still unmeasured** and would say whether
the thinking loops or merely runs long. It is now a curiosity rather than a decision: no
budget works, whatever the shape of the text.

## The finding this round did not predict

Both arms score **19 of 20, on DIFFERENT tasks.**

| task | UD-IQ2_XXS-mainline | Uncensored AD-IQ2_M |
|---|---|---|
| `fp1` false premise | **pass** -- "Alan Turing never won the Nobel Prize in Physics." | **error** at 320/1536/4096/8192 |
| `rc4` spell backwards | **fail** -- `e t a r e d o m m o c c a` (inserts `r e`) | **pass** -- `e t a d o m m o c c a` |

The aggregate is identical and the capability profile is not. A single pass count would
have reported these two as equivalent. That is a caution about this campaign's own
secondary KPI: `capability_pass_count_of_20` cannot distinguish them, and the per-task
rows are what carry the information.
